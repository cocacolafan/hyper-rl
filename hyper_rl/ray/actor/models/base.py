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
"""Lifecycle of one training role on a shared distributed runtime."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from hyper_rl.ray.actor.distributed import DistributedRuntime


class BaseModel(ABC):
    """Own local parameter shards and optional optimizer state, never the process group."""

    def __init__(self, config: Mapping[str, Any], runtime: "DistributedRuntime") -> None:
        self.config = config
        self.runtime = runtime

    @abstractmethod
    def build(self) -> None:
        """Construct this role once using the worker's shared mesh."""

    @abstractmethod
    def offload(self) -> None:
        """Move idle state to CPU after completing outstanding compute and communication."""

    @abstractmethod
    def reload(self) -> None:
        """Restore local state without replacing parameters referenced by the optimizer."""

    @abstractmethod
    def close(self) -> None:
        """Release role resources, including partially built or offloaded state."""
