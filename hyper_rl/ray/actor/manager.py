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

from hyper_rl.config.schema import _trainer_data_parallel_size, _trainer_world_size, required_mapping
from hyper_rl.ray.actor.trainer import build_trainer
from hyper_rl.ray.actor.worker import ActorWorker
from hyper_rl.ray.data import BatchRef
from hyper_rl.ray.placement_group import RolePlacement


@ray.remote(num_cpus=1)
class ActorManager:
    """Coordinate all training ranks without joining their process group."""

    def __init__(self, config: Mapping[str, Any], placement: RolePlacement) -> None:
        self.config = config
        self.placement = placement
        self.workers: list[Any] = []
        self.active_batch_id: int | None = None
        self.last_batch_id = -1
        self.policy_version = 0
        world_size = len(placement.rank_to_bundle_id)
        train = required_mapping(config, "train")
        self.max_policy_lag_updates = train.get("max_policy_lag_updates", 0)
        if type(self.max_policy_lag_updates) is not int or self.max_policy_lag_updates < 0:
            raise ValueError("train.max_policy_lag_updates must be a non-negative integer")
        accelerator = required_mapping(train, "accelerator")
        self.dp_size = _trainer_data_parallel_size(accelerator)
        expected = _trainer_world_size(accelerator)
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

    def prepare_batch(self, ref: BatchRef) -> None:
        """Forward nested references without fetching the training tensors here."""
        if self.active_batch_id is not None:
            raise RuntimeError("A training batch is already active")
        if ref.batch_id <= self.last_batch_id:
            raise ValueError("Stale batch id")
        lag = self.policy_version - ref.policy_version
        if lag < 0 or lag > self.max_policy_lag_updates:
            raise ValueError(f"Policy lag {lag} outside [0, {self.max_policy_lag_updates}]")
        if ref.dp_size != self.dp_size:
            raise ValueError("Batch DP size differs from the training mesh")
        try:
            ranks = ray.get([worker.prepare_batch.remote(ref) for worker in self.workers], timeout=180)
            peers = len(self.workers) // ref.dp_size
            if sorted(ranks) != [rank for rank in range(ref.dp_size) for _ in range(peers)]:
                raise RuntimeError(f"Unexpected DP rank assignments: {ranks}")
        except BaseException:
            self._kill_workers()
            raise
        self.active_batch_id = ref.batch_id

    def train(self, ref: BatchRef) -> None:
        """Advance the policy only after all ranks complete the update."""
        self.prepare_batch(ref)
        self.train_step(ref.batch_id)
        self.policy_version += 1
        self.finish_batch(ref.batch_id)

    def train_step(self, batch_id: int) -> None:
        """Run the selected trainer on the prepared worker shards."""
        if self.active_batch_id != batch_id:
            raise ValueError(f"No active training batch {batch_id}")
        raise NotImplementedError("Ray trainer execution is not connected to worker batches yet")

    def finish_batch(self, batch_id: int) -> None:
        """Confirm consumption only after every worker releases its local batch."""
        if self.active_batch_id != batch_id:
            raise ValueError(f"No active training batch {batch_id}")
        try:
            ray.get([worker.finish_batch.remote(batch_id) for worker in self.workers], timeout=60)
        except BaseException:
            self._kill_workers()
            raise
        self.active_batch_id = None
        self.last_batch_id = batch_id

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
