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

from hyper_rl.config.schema import optional_mapping
from hyper_rl.ray.placement_group import RolePlacement
from hyper_rl.ray.rollout.engine import server_options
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
            if self.router is None:
                return urls[0]
            self.router.register(urls)
            return self.router.url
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

    def shutdown(self) -> None:
        """Release the owned replicas before the driver removes the placement group."""
        self.closed = True
        try:
            if self.replicas:
                ray.get([ref for replica in self.replicas for ref in replica.shutdown()], timeout=15)
        finally:
            while self.replicas:
                self.replicas.pop().close()
            if self.router is not None:
                self.router.shutdown()
