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
"""Run the Ray resource driver with python -m hyper_rl.ray.main CONFIG [--section.field=value]."""

from contextlib import ExitStack
import logging
import os
from typing import Any, Mapping

import ray

from hyper_rl.cli import parse_config
from hyper_rl.config.schema import _positive_integer, required_mapping
from hyper_rl.ray.config import RayResources, resolve_resources
from hyper_rl.ray.placement_group import Placement, create_placement
from hyper_rl.ray.rollout.manager import RolloutManager
from hyper_rl.ray.actor.manager import ActorManager


def create_managers(
    config: Mapping[str, Any], resources: RayResources, placement: Placement, cleanup: ExitStack,
) -> tuple[RolloutManager, ActorManager]:
    """Start both roles and register cleanup even if the second role fails."""
    rollout_manager = RolloutManager.remote(config, placement.rollout)
    cleanup.callback(ray.kill, rollout_manager)
    rollout_url = ray.get(rollout_manager.start.remote(), timeout=900)
    cleanup.callback(lambda: ray.get(rollout_manager.shutdown.remote(), timeout=30))
    logging.info("Rollout endpoint: %s", rollout_url)

    # Free shared devices before constructing the training world.
    if resources.colocate:
        ray.get(rollout_manager.stop_engines.remote(), timeout=30)

    actor_manager = ActorManager.remote(config, placement.actor)
    cleanup.callback(ray.kill, actor_manager)
    ray.get(actor_manager.ready.remote(), timeout=2700)
    cleanup.callback(lambda: ray.get(actor_manager.shutdown.remote(), timeout=45))
    return rollout_manager, actor_manager


def train(rollout_manager: RolloutManager, actor_manager: ActorManager, max_steps: int) -> None:
    """Run one synchronous batch at a time."""
    for batch_id in range(max_steps):
        batch_ref = rollout_manager.generate.remote(batch_id)
        ray.get(actor_manager.train.remote(batch_ref))
        ray.get(rollout_manager.training_completed.remote(batch_id))


def main() -> None:
    """Initialize both managers and run the synchronous training loop."""
    config = parse_config("Hyper-RL Ray driver")
    max_steps = _positive_integer(required_mapping(config, "train"), "max_steps", "train")
    ray_config = required_mapping(config, "ray")
    resources = resolve_resources(ray_config)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("Launch the Ray driver once with Python, without torchrun")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ray.init()
    try:
        logging.info("Reserving %d bundles for %s", resources.num_bundles, resources)
        with create_placement(resources) as placement, ExitStack() as cleanup:
            rollout_manager, actor_manager = create_managers(config, resources, placement, cleanup)
            train(rollout_manager, actor_manager, max_steps)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
