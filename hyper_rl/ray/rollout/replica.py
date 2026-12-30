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
"""Group node-local SGLang actors into one distributed inference replica."""

from itertools import groupby
from typing import Any, Mapping

import ray

from hyper_rl.config.schema import _positive_integer
from hyper_rl.ray.placement_group import RolePlacement
from hyper_rl.ray.rollout.engine import SGLangEngine


def _slice(placement: RolePlacement, start: int, stop: int) -> RolePlacement:
    return RolePlacement(
        group=placement.group,
        rank_to_bundle_id=placement.rank_to_bundle_id[start:stop],
        rank_to_node_ip=placement.rank_to_node_ip[start:stop],
        rank_to_npu_id=placement.rank_to_npu_id[start:stop],
        npu_per_worker=placement.npu_per_worker,
    )


class SGLangReplica:
    """One HTTP endpoint backed by one engine actor per participating node."""

    def __init__(self, replica_id: int, placement: RolePlacement, dp_size: int) -> None:
        """Split this replica's placement into one local placement per physical node.

        build_replicas already sliced the IP-sorted ranks by npus_per_replica,
        so consecutive equal IPs identify this replica's NPUs on one node.
        start() launches one engine per entry in self.nodes.

        A replica spanning multiple nodes uses distinct node ranks and a shared
        dist_init_addr. Replicas sharing a node get disjoint NPU slices, which
        each server applies through ASCEND_RT_VISIBLE_DEVICES.
        """

        self.replica_id = replica_id
        self.nodes: list[RolePlacement] = []
        self.engines: list[Any] = []
        start = 0
        for _, node_ips in groupby(placement.rank_to_node_ip):
            stop = start + len(list(node_ips))
            self.nodes.append(_slice(placement, start, stop))
            start = stop
        if len({len(node.rank_to_npu_id) for node in self.nodes}) != 1:
            raise ValueError(f"Replica {replica_id} requires equal NPU counts on all nodes")
        if len(self.nodes) > 1 and dp_size != 1:
            raise ValueError(f"Multi-node replica {replica_id} requires sglang.dp_size=1")

    def start(self, options: dict[str, Any]) -> list[ray.ObjectRef]:
        """Submit all nodes together. Ray resolves the leader's address before each launch."""
        for node in self.nodes:
            engine = SGLangEngine.options(
                num_cpus=node.npu_per_worker,
                resources={"NPU": node.npu_per_worker},
                scheduling_strategy=node.strategy(0),
                runtime_env={
                    "env_vars": {"RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "1"}
                },
            ).remote(self.replica_id, node)
            self.engines.append(engine)

        nnodes = len(self.nodes)
        address = self.engines[0].reserve_dist_address.remote() if nnodes > 1 else None
        return [
            engine.start.remote(dict(options, nnodes=nnodes, node_rank=rank), address)
            for rank, engine in enumerate(self.engines)
        ]

    def readiness_checks(self) -> list[ray.ObjectRef]:
        """Check the leader's HTTP endpoint and every follower's process."""
        return [engine.ready.remote() for engine in self.engines]

    def shutdown(self) -> list[ray.ObjectRef]:
        """Signal every node before waiting for any server to exit."""
        return [engine.shutdown.remote() for engine in self.engines]

    def close(self) -> None:
        """Release the Ray handles even after a partial startup."""
        while self.engines:
            ray.kill(self.engines.pop())


def build_replicas(rollout: Mapping[str, Any], placement: RolePlacement) -> list[SGLangReplica]:
    """Validate the complete topology before creating actors or starting a router."""
    count = _positive_integer(rollout, "num_replicas", "rollout")
    width = _positive_integer(rollout, "npus_per_replica", "rollout")
    if count * width != len(placement.rank_to_bundle_id):
        raise ValueError("rollout.num_replicas * rollout.npus_per_replica must equal ray.rollout_num_npus")
    return [
        SGLangReplica(i, _slice(placement, i * width, (i + 1) * width), rollout["sglang"]["dp_size"])
        for i in range(count)
    ]
