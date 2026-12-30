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
"""Rank-local HyperParallel state shared by the training roles."""

import random
from typing import Any, Mapping

import torch
import torch.distributed as dist

from hyper_parallel.trainer.config import normalize_distributed_setup_overrides
from hyper_parallel.trainer.runtime.distributed import (
    create_distributed_setup_from_config,
    initialize_distributed,
)
from hyper_rl.config.resolve import build_runtime_config


class DistributedRuntime:
    """Own one training world and its shared mesh for the worker lifetime."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = build_runtime_config(config)
        initialize_distributed(self.config.training.backend)
        self.setup = create_distributed_setup_from_config(self.config)
        normalize_distributed_setup_overrides(self.setup, self.config)
        accelerator = self.config.accelerator
        needs_fsdp = accelerator.tp_size > 1 or accelerator.cp_size > 1 or getattr(
            self.config.fsdp_config, "enable_offload", False,
        )
        if needs_fsdp and self.setup.strategy_config is None:
            self.setup.strategy_config = self.config.fsdp_config
        self.mesh = self.setup.mesh_context
        seed = int(self.config.training.seed)
        random.seed(seed)
        torch.manual_seed(seed)

    def check_world(self) -> int:
        """Exercise the NPU collective backend before loading any model."""
        value = torch.tensor([dist.get_rank() + 1], device="npu:0", dtype=torch.int32)
        dist.all_reduce(value)
        return int(value.item())

    def shutdown(self) -> None:
        """Destroy the shared world only when training stops."""
        dist.destroy_process_group()
