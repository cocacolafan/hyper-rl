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
"""Manage model residency inside a single training rank."""

from contextlib import ExitStack
from typing import TYPE_CHECKING, Any, Callable, Mapping

from hyper_rl.ray.actor.models.base import BaseModel

if TYPE_CHECKING:
    from hyper_rl.ray.actor.distributed import DistributedRuntime


class ModelManager:
    """Keep at most one role active. All training ranks must switch in the same order."""

    def __init__(self, config: Mapping[str, Any], runtime: "DistributedRuntime") -> None:
        self.config = config
        self.runtime = runtime
        self.models: dict[str, BaseModel] = {}
        self.active_role: str | None = None

    def init_models(self) -> tuple[str, ...]:
        """Load the algorithm's roles after the worker has joined the training world."""
        if self.models:
            raise RuntimeError("Training models already initialized")
        # Keep training backend imports out of the driver and both Ray managers.
        from hyper_rl.ray.actor.models.roles import model_factories

        try:
            for role, factory in model_factories(self.config).items():
                self.register(role, factory)
        except BaseException:
            self.shutdown()
            raise
        return tuple(self.models)

    def register(self, role: str, model_type: Callable[[Mapping[str, Any], "DistributedRuntime"], BaseModel]) -> None:
        """Build and offload one role before allocating the next role's shards."""
        if role in self.models:
            raise ValueError(f"Model already registered: {role}")
        if self.active_role is not None:
            raise RuntimeError("Offload the active model before registering another role")
        model = model_type(self.config, self.runtime)
        try:
            model.build()
            model.offload()
        except BaseException:
            model.close()
            raise
        self.models[role] = model

    def activate(self, role: str) -> BaseModel:
        """Return the selected model after restoring its local shards."""
        model = self.models[role]
        if role != self.active_role:
            self.offload()
            model.reload()
            self.active_role = role
        return model

    def offload(self) -> None:
        """Release the active role's device memory while retaining the shared mesh."""
        if self.active_role is not None:
            self.models[self.active_role].offload()
            self.active_role = None

    def shutdown(self) -> None:
        """Close all roles before the worker destroys its process group."""
        self.active_role = None
        with ExitStack() as cleanup:
            for model in self.models.values():
                cleanup.callback(model.close)
            self.models.clear()
