# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Reserve a single Ray placement group and partition its device-ordered bundles."""

from contextlib import contextmanager
from dataclasses import dataclass
from ipaddress import ip_address
import os
from typing import Any, Generator

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from hyper_rl.ray.config import RayResources


@ray.remote(num_cpus=1, resources={"NPU": 1})
class InfoActor:
    """Temporarily occupy one bundle while the driver discovers its NPU."""

    def get_ip_and_npu_id(self) -> tuple[str, int]:
        """Return the node IP and the NPU assigned to this bundle."""
        return ray.util.get_node_ip_address(), self.assigned_npu()

    @staticmethod
    def assigned_npu() -> int:
        """Check the device binding shared by probes and role workers."""
        devices = ray.get_runtime_context().get_accelerator_ids().get("NPU", [])
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        if len(devices) != 1 or visible != str(devices[0]):
            raise RuntimeError(
                f"Expected one Ray-assigned NPU, "
                f"got {devices} with visible devices {visible!r}"
            )

        return int(devices[0])


@dataclass(frozen=True)
class RolePlacement:
    """A manager's slice of the placement group, ordered by local rank."""

    group: Any
    rank_to_bundle_id: tuple[int, ...]
    rank_to_node_ip: tuple[str, ...]
    rank_to_npu_id: tuple[int, ...]
    npu_per_worker: float

    def strategy(self, rank: int) -> Any:
        """Bind the role's rank to its original Ray bundle."""
        return PlacementGroupSchedulingStrategy(
            placement_group=self.group,
            placement_group_bundle_index=self.rank_to_bundle_id[rank],
        )


@dataclass(frozen=True)
class Placement:
    """Driver-owned resource assignments for both managers."""

    actor: RolePlacement
    rollout: RolePlacement


def _probe_bundles_location(pg: Any, num_bundles: int) -> list[tuple[str, int]]:
    """Return node IPs and NPU IDs in original bundle order and release all temporary actors."""
    actors = []
    try:
        for bundle_id in range(num_bundles):
            actor = InfoActor.options(
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg,
                    placement_group_bundle_index=bundle_id,
                ),
            ).remote()
            actors.append(actor)
        return ray.get([actor.get_ip_and_npu_id.remote() for actor in actors], timeout=120)
    finally:
        for actor in actors:
            ray.kill(actor)


def assign_roles(
    resources: RayResources,
    group: Any,
    locations: list[tuple[str, int]]
) -> Placement:
    """Order bundles by numeric node IP and local NPU ID before assigning role ranks."""

    if len(locations) != resources.num_bundles or len(set(locations)) != len(locations):
        raise RuntimeError(f"Expected one distinct NPU per bundle, got {locations}")

    ordered = sorted(
        enumerate(locations),
        key=lambda item: (ip_address(item[1][0]).packed, item[1][1])
    )

    def role_placement(start: int, stop: int) -> RolePlacement:
        selected = ordered[start:stop]
        return RolePlacement(
            group=group,
            rank_to_bundle_id=tuple(index for index, _ in selected),
            rank_to_node_ip=tuple(ip for _, (ip, _) in selected),
            rank_to_npu_id=tuple(npu for _, (_, npu) in selected),
            npu_per_worker=0.5 if resources.colocate else 1,
        )

    actor = role_placement(0, resources.actor_num_npus)
    rollout = (
        actor
        if resources.colocate
        else role_placement(resources.actor_num_npus, resources.num_bundles)
    )

    return Placement(actor=actor, rollout=rollout)


@contextmanager
def create_placement(resources: RayResources) -> Generator[Placement, None, None]:
    """Probe each bundle with an InfoActor, then release the group on driver exit."""
    bundles = [{"CPU": 1, "NPU": 1} for _ in range(resources.num_bundles)]
    pg = ray.util.placement_group(bundles, strategy="PACK")
    try:
        ray.get(pg.ready(), timeout=120)
        locations = _probe_bundles_location(pg, resources.num_bundles)
        yield assign_roles(resources, pg, locations)
    finally:
        ray.util.remove_placement_group(pg)
