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
"""Rollout process management."""

import time
from typing import Any, Mapping

import ray

from hyper_rl.config.schema import _trainer_data_parallel_size, optional_mapping, required_mapping
from hyper_rl.ray.data import BatchRef, Prompt
from hyper_rl.ray.data.batch_builder import publish_batch
from hyper_rl.ray.placement_group import RolePlacement
from hyper_rl.ray.rollout.engine import server_options
from hyper_rl.ray.rollout.generation import SGLangGenerator
from hyper_rl.ray.rollout.reward import RLVRReward
from hyper_rl.ray.rollout.replica import SGLangReplica, build_replicas
from hyper_rl.ray.rollout.router import SGLangRouter


@ray.remote(num_cpus=1)
class RolloutManager:
    """Own the Rollout replicas for the lifetime of the driver placement."""

    def __init__(self, config: Mapping[str, Any], placement: RolePlacement) -> None:
        self.config = config
        self.placement = placement
        self.router: SGLangRouter | None = None
        self.replicas: list[SGLangReplica] = []
        self.closed = False
        self.policy_version = 0
        self.generator = SGLangGenerator(config)
        self.reward = RLVRReward()
        train = required_mapping(config, "train")
        self.train_dp_size = _trainer_data_parallel_size(required_mapping(train, "accelerator"))
        self.pending_batch: BatchRef | None = None

    def start(self) -> str:
        """Return the single server URL or the shared router endpoint."""
        if self.closed:
            raise RuntimeError("RolloutManager is closed")
        if self.replicas:
            raise RuntimeError("Rollout replicas already started")
        rollout = optional_mapping(self.config, "rollout")
        if rollout.get("engine") != "sglang":
            raise ValueError("Ray rollout requires rollout.engine=sglang")
        engine_options = server_options(self.config)
        self.replicas = build_replicas(rollout, self.placement)
        options = optional_mapping(rollout, "router")
        try:
            if len(self.replicas) > 1:
                self.router = SGLangRouter(
                    host=ray.util.get_node_ip_address(),
                    port=options.get("port", 0),
                    policy=options.get("policy", "cache_aware"),
                )
                self.router.start()
            launches = [ref for replica in self.replicas for ref in replica.start(engine_options)]
            endpoints = ray.get(launches, timeout=240)
            urls = [url for url in endpoints if url is not None]
            if len(set(urls)) != len(self.replicas) or len(urls) != len(self.replicas):
                raise RuntimeError(f"Expected one distinct leader URL per replica, got {urls}")
            self._wait_for_engines()
            if self.router is not None:
                self.router.register(urls)
            self.generator.endpoint = self.router.url if self.router is not None else urls[0]
            return self.generator.endpoint
        except BaseException:
            self.shutdown()
            raise

    def _wait_for_engines(self, timeout: float = 600) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            checks = [ref for replica in self.replicas for ref in replica.readiness_checks()]
            if all(ray.get(checks, timeout=10)):
                return
            time.sleep(0.5)
        raise TimeoutError("SGLang replicas did not become ready")

    def get_replicas(self) -> list[SGLangReplica]:
        """Return the logical replicas in replica order."""
        if not self.replicas:
            raise RuntimeError("Rollout replicas are not running")
        return self.replicas

    def generate(self, batch_id: int) -> BatchRef:
        """Tag generation with the policy actually loaded by the inference replicas."""
        if self.closed or self.pending_batch is not None:
            raise RuntimeError("Rollout manager closed or previous batch still pending")

        prompts = self._get_prompts(batch_id)
        policy_version = self.policy_version
        samples = self.generator.generate(prompts)
        scored = self.reward.score(prompts, samples)
        self.pending_batch = publish_batch(scored, batch_id, policy_version, self.train_dp_size)
        return self.pending_batch

    def _get_prompts(self, batch_id: int) -> tuple[Prompt, ...]:
        """Return tokenized records with unpadded input_ids and canonical ground truths."""
        raise NotImplementedError("Ray dataset sampling is not connected yet")

    def training_completed(self, batch_id: int) -> None:
        """Release producer references only after the matching batch is consumed."""
        if self.pending_batch is None or self.pending_batch.batch_id != batch_id:
            raise ValueError(f"No pending rollout batch {batch_id}")
        self.pending_batch = None

    def shutdown(self) -> None:
        """Release all services and any unconsumed batch on job teardown."""
        self.closed = True
        self.pending_batch = None
        self.stop_engines()

    def stop_engines(self) -> None:
        """Free colocated devices while keeping the object owner alive."""
        self.generator.endpoint = None
        try:
            if self.replicas:
                ray.get([ref for replica in self.replicas for ref in replica.shutdown()], timeout=15)
        finally:
            while self.replicas:
                self.replicas.pop().close()
            if self.router is not None:
                self.router.shutdown()
