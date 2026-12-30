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
"""Ray management of the training ranks."""

import logging
from typing import Any, Mapping

import ray

from hyper_rl.config.schema import _trainer_world_size, required_mapping
from hyper_rl.ray.actor.trainer import build_trainer
from hyper_rl.ray.actor.worker import ActorWorker
from hyper_rl.ray.placement_group import RolePlacement


@ray.remote(num_cpus=1)
class ActorManager:
    """Coordinate all training ranks without joining their process group."""

    def __init__(self, config: Mapping[str, Any], placement: RolePlacement) -> None:
        self.config = config
        self.placement = placement
        self.workers: list[Any] = []
        world_size = len(placement.rank_to_bundle_id)
        train = required_mapping(config, "train")
        expected = _trainer_world_size(required_mapping(train, "accelerator"))
        if expected != world_size:
            raise ValueError(f"Training topology requires {expected} ranks, got {world_size} Actor workers")

        share = placement.npu_per_worker
        try:
            for rank in range(world_size):
                worker = ActorWorker.options(
                    num_cpus=share,
                    resources={"NPU": share},
                    scheduling_strategy=placement.strategy(rank),
                ).remote(rank, world_size)
                self.workers.append(worker)
            self._verify_placement()
            self._init_distributed()
            roles = self._init_models()
            self.trainer = build_trainer(config, roles)
        except BaseException:
            self._kill_workers()
            raise

    def ready(self) -> bool:
        """Report readiness after every rank has built and offloaded all required roles."""
        return bool(self.workers)

    def _verify_placement(self) -> None:
        placement = self.placement
        identities = ray.get([worker.identity.remote() for worker in self.workers], timeout=120)
        for rank, (node_ip, device_id, pid) in enumerate(identities):
            bundle_id = placement.rank_to_bundle_id[rank]
            if node_ip != placement.rank_to_node_ip[rank]:
                raise RuntimeError(f"Bundle {bundle_id} expected node {placement.rank_to_node_ip[rank]}, got {node_ip}")
            expected_npu = placement.rank_to_npu_id[rank]
            if device_id != expected_npu:
                raise RuntimeError(f"Bundle {bundle_id} expected NPU {expected_npu}, got {device_id}")
            logging.info(
                "ActorWorker rank=%d bundle=%d node=%s npu=%d pid=%d",
                rank, bundle_id, node_ip, device_id, pid
            )

    def _init_distributed(self) -> None:
        world_size = len(self.workers)
        host, port = ray.get(self.workers[0].master_address.remote(), timeout=30)
        pending = [
            worker.init_distributed.remote(self.config, host, port)
            for worker in self.workers
        ]
        sums = ray.get(pending, timeout=600)
        if sums != [world_size * (world_size + 1) // 2] * world_size:
            raise RuntimeError(f"Unexpected training all-reduce results: {sums}")
        logging.info("Training world ready with %d ranks", world_size)

    def _init_models(self) -> tuple[str, ...]:
        """Wait for all rank-local model managers before admitting training work."""
        roles = ray.get([worker.init_models.remote() for worker in self.workers], timeout=1800)
        if not roles[0] or any(names != roles[0] for names in roles):
            raise RuntimeError(f"Inconsistent training roles across ranks: {roles}")
        logging.info("Training roles initialized and offloaded: %s", roles[0])
        return roles[0]

    def shutdown(self) -> None:
        """Close all ranks together, including after a failed shutdown."""
        try:
            if self.workers:
                ray.get([worker.shutdown.remote() for worker in self.workers], timeout=30)
        finally:
            self._kill_workers()

    def _kill_workers(self) -> None:
        while self.workers:
            ray.kill(self.workers.pop())
