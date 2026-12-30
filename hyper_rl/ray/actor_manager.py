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
"""Actor process management."""

from typing import Any

from hyper_rl.ray.placement_group import RolePlacement
from hyper_rl.ray.worker import RankWorker, start_workers


class ActorWorker(RankWorker):
    """Actor and optional Critic share this training process and NPU."""


class ActorManager:
    """Own the Actor workers for the lifetime of the driver placement."""

    def __init__(self, placement: RolePlacement) -> None:
        self.placement = placement
        self.workers: list[Any] = []

    def start(self) -> None:
        """Launch one Actor process per assigned bundle."""
        if self.workers:
            raise RuntimeError("Actor workers already started")
        self.workers = start_workers(self.placement, ActorWorker)
