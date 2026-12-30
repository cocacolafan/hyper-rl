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
"""Pure on-policy distillation schedule."""

from typing import Any

from .base import Trainer, TrainingGroup


class OPDTrainer(Trainer):
    """Use frozen teachers and update only the student policy."""

    def __init__(self, roles: tuple[str, ...]) -> None:
        super().__init__(roles)
        if not self.teachers:
            raise ValueError("OPD requires at least one teacher")

    def run_step(self, group: TrainingGroup) -> dict[str, Any]:
        """Keep the student active from anchor recomputation through update."""
        self.compute_log_probs(group, "actor")
        group.prepare_targets()
        return {"actor": group.update("actor")}
