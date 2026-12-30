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
"""Select the algorithm schedule after all ranks agree on their model roles."""

from typing import Any, Mapping

from hyper_rl.config.schema import required_mapping
from hyper_rl.distillation.config import parse_distillation_config

from .base import Trainer
from .opd import OPDTrainer
from .ppo import PPOTrainer


def build_trainer(config: Mapping[str, Any], roles: tuple[str, ...]) -> Trainer:
    """Use pure OPD only when distillation replaces the task objective."""
    distillation = parse_distillation_config(config.get("distillation"), local_teachers=True)
    if distillation.enabled and not distillation.use_task_rewards:
        return OPDTrainer(roles)
    algorithm = required_mapping(config, "algorithm")["name"]
    if algorithm == "ppo":
        train = required_mapping(config, "train")
        return PPOTrainer(roles, train.get("old_log_prob_source", "rollout"))
    raise ValueError(f"Unsupported Ray training algorithm: {algorithm}")
