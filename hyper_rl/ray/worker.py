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
"""Process startup shared by the two Ray managers."""

import logging
import os
from typing import Any

import ray

from hyper_rl.ray.placement_group import InfoActor, RolePlacement


class RankWorker:
    """One process with a role-local rank and a single visible NPU."""

    def __init__(self, rank: int, world_size: int) -> None:
        self.rank = rank
        self.world_size = world_size

    def identity(self) -> tuple[str, int, int]:
        """Report the real device and PID before model initialization."""
        return ray.util.get_node_ip_address(), InfoActor.assigned_npu(), os.getpid()


def start_workers(placement: RolePlacement, worker_type: type[RankWorker]) -> list[Any]:
    """Start all ranks for one manager and verify their physical placement."""
    # Each bundle has one CPU and one NPU. Shared roles each reserve half of both.
    share = placement.npu_per_worker
    worker = ray.remote(num_cpus=share, resources={"NPU": share})(worker_type)
    world_size = len(placement.rank_to_bundle_id)
    workers = [
        worker.options(scheduling_strategy=placement.strategy(rank)).remote(rank, world_size)
        for rank in range(world_size)
    ]
    identities = ray.get([handle.identity.remote() for handle in workers], timeout=120)
    for rank, (node_ip, device_id, pid) in enumerate(identities):
        bundle_id = placement.rank_to_bundle_id[rank]
        if node_ip != placement.rank_to_node_ip[rank]:
            raise RuntimeError(f"Bundle {bundle_id} expected node {placement.rank_to_node_ip[rank]}, got {node_ip}")
        expected_npu = placement.rank_to_npu_id[rank]
        if device_id != expected_npu:
            raise RuntimeError(f"Bundle {bundle_id} expected NPU {expected_npu}, got {device_id}")
        logging.info(
            "%s rank=%d bundle=%d node=%s npu=%d pid=%d", worker_type.__name__, rank, bundle_id, node_ip, device_id, pid,
        )
    return workers
