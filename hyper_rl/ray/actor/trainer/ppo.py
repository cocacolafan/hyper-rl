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
"""PPO with optional reference and distillation targets."""

from typing import Any

from .base import Trainer, TrainingGroup


class PPOTrainer(Trainer):
    """Prepare all fixed PPO targets before updating actor and critic."""

    def __init__(self, roles: tuple[str, ...], old_log_prob_source: str) -> None:
        super().__init__(roles)
        if "critic" not in roles:
            raise ValueError("PPO requires a critic")
        if old_log_prob_source not in ("actor", "rollout"):
            raise ValueError(f"Unknown old_log_prob_source: {old_log_prob_source}")
        self.recompute_anchor = bool(self.teachers) or old_log_prob_source == "actor"

    def run_step(self, group: TrainingGroup) -> dict[str, Any]:
        """Compute probabilities, values and targets, then update both roles."""
        if self.recompute_anchor:
            self.compute_log_probs(group, "actor")
        if "reference" in self.roles:
            self.compute_log_probs(group, "reference")
        group.switch_model("critic")
        group.compute_values()
        group.prepare_targets()
        group.switch_model("actor")
        actor = group.update("actor")
        group.switch_model("critic")
        critic = group.update("critic")
        return {"actor": actor, "critic": critic}
