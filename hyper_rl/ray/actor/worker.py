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
"""One Ray process per training rank."""

import os
import socket
from typing import Any, Mapping

import ray

from hyper_rl.ray.actor.model_manager import ModelManager
from hyper_rl.ray.placement_group import InfoActor


@ray.remote(num_cpus=1, resources={"NPU": 1})
class ActorWorker:
    """Actor and optional Critic share this training process and NPU."""

    def __init__(self, rank: int, world_size: int) -> None:
        self.rank = rank
        self.world_size = world_size
        self.runtime = None
        self.model_manager: ModelManager | None = None

    def identity(self) -> tuple[str, int, int]:
        """Report the real device and PID before model initialization."""
        return ray.util.get_node_ip_address(), InfoActor.assigned_npu(), os.getpid()

    def master_address(self) -> tuple[str, int]:
        """Select the training rendezvous endpoint on rank zero."""
        host = ray.util.get_node_ip_address()
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        with socket.socket(family) as sock:
            sock.bind((host, 0))
            return host, sock.getsockname()[1]

    def init_distributed(
        self,
        config: Mapping[str, Any],
        master_addr: str,
        master_port: int
    ) -> int:
        """Join the training world and verify communication across all ranks."""

        if self.runtime is not None:
            raise RuntimeError("Training runtime already initialized")
        # Ray exposes only the assigned NPU to this process.
        os.environ.update(
            MASTER_ADDR=master_addr, MASTER_PORT=str(master_port),
            RANK=str(self.rank), WORLD_SIZE=str(self.world_size), LOCAL_RANK="0",
        )
        # Import the training backend only inside a worker with its rank environment set.
        from hyper_rl.ray.actor.distributed import DistributedRuntime

        self.runtime = DistributedRuntime(config)
        self.model_manager = ModelManager(config, self.runtime)
        return self.runtime.check_world()

    def init_models(self) -> tuple[str, ...]:
        """Build rank-local shards in the same order on all workers."""
        if self.model_manager is None:
            raise RuntimeError("Initialize the training world before loading models")
        return self.model_manager.init_models()

    def shutdown(self) -> None:
        """Release the process group before the worker exits."""

        try:
            if self.model_manager is not None:
                self.model_manager.shutdown()
                self.model_manager = None
        finally:
            if self.runtime is not None:
                self.runtime.shutdown()
                self.runtime = None
