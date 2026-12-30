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
"""Ray resource settings for Actor and Rollout."""

from dataclasses import dataclass, fields
from typing import Any, Mapping

from hyper_rl.config.schema import _positive_integer


@dataclass(frozen=True)
class RayResources:
    """NPU counts and sharing policy across the cluster."""

    actor_num_npus: int
    rollout_num_npus: int
    colocate: bool

    @property
    def num_bundles(self) -> int:
        """Reserve one bundle per physical NPU."""
        return self.actor_num_npus if self.colocate else self.actor_num_npus + self.rollout_num_npus


def resolve_resources(ray_config: Mapping[str, Any]) -> RayResources:
    """Read only the ray section of the recipe."""
    supported_keys = [field.name for field in fields(RayResources)]
    for key in ray_config:
        if key not in supported_keys:
            raise ValueError(f"Unsupported ray.{key}. Supported keys: {', '.join(supported_keys)}")

    actor_num_npus = _positive_integer(ray_config, "actor_num_npus", "ray")
    rollout_num_npus = _positive_integer(ray_config, "rollout_num_npus", "ray")
    colocate = ray_config.get("colocate")
    if not isinstance(colocate, bool):
        raise ValueError("ray.colocate must be true or false")
    if colocate and actor_num_npus != rollout_num_npus:
        raise ValueError("Sharing NPUs requires ray.actor_num_npus and ray.rollout_num_npus to be equal")

    return RayResources(actor_num_npus=actor_num_npus, rollout_num_npus=rollout_num_npus, colocate=colocate)
