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
"""Algorithm scheduling inside the training manager."""

from abc import ABC, abstractmethod
from typing import Any, Protocol


class TrainingGroup(Protocol):
    """Collective operations on a batch already held by the training workers."""

    def switch_model(self, role: str | None) -> None:
        """Wait for every rank to activate the role or offload it for None."""
        ...

    def compute_log_probs(self, role: str) -> None:
        """Keep the selected policy's probabilities on each worker."""
        ...

    def compute_values(self) -> None:
        """Compute critic values including the bootstrap position."""
        ...

    def prepare_targets(self) -> None:
        """Finalize fixed targets and validate them before optimization."""
        ...

    def update(self, role: str) -> dict[str, Any]:
        """Apply an optimizer update and return reduced metrics."""
        ...


class Trainer(ABC):
    """Schedule model operations without owning the batch or the Ray workers."""

    def __init__(self, roles: tuple[str, ...]) -> None:
        if "actor" not in roles:
            raise ValueError("Training requires an actor")
        self.roles = roles
        self.teachers = tuple(role for role in roles if role.startswith("teacher:"))

    def train_step(self, group: TrainingGroup) -> dict[str, Any]:
        """Run one prepared batch and release the active model on success."""
        for teacher in self.teachers:
            self.compute_log_probs(group, teacher)
        metrics = self.run_step(group)
        group.switch_model(None)
        return metrics

    @staticmethod
    def compute_log_probs(group: TrainingGroup, role: str) -> None:
        """Switch the complete group before entering model collectives."""
        group.switch_model(role)
        group.compute_log_probs(role)

    @abstractmethod
    def run_step(self, group: TrainingGroup) -> dict[str, Any]:
        """Run the algorithm after any teacher forwards."""
