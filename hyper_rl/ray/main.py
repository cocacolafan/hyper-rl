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

import ray

from hyper_rl.cli import parse_config
from hyper_rl.config.schema import required_mapping
from hyper_rl.ray.config import resolve_resources
from hyper_rl.ray.placement_group import create_placement
from hyper_rl.ray.rollout.manager import RolloutManager
from hyper_rl.ray.actor.manager import ActorManager


def main() -> None:
    """Load the RL recipe and report the actual device mapping for each role."""
    config = parse_config("Hyper-RL Ray driver")
    ray_config = required_mapping(config, "ray")
    resources = resolve_resources(ray_config)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("Launch the Ray driver once with Python, without torchrun")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ray.init()
    try:
        logging.info("Reserving %d bundles for %s", resources.num_bundles, resources)
        with create_placement(resources) as placement, ExitStack() as cleanup:
            rollout_manager = RolloutManager.remote(config, placement.rollout)
            serving = cleanup.enter_context(ExitStack())
            serving.callback(ray.kill, rollout_manager)
            rollout_url = ray.get(rollout_manager.start.remote(), timeout=900)
            serving.callback(lambda: ray.get(rollout_manager.shutdown.remote(), timeout=30))
            logging.info("Rollout endpoint: %s", rollout_url)

            # The startup check has no generation phase or SGLang sleep/resume yet.
            if resources.colocate:
                serving.close()

            actor_manager = ActorManager.remote(config, placement.actor)
            cleanup.callback(ray.kill, actor_manager)
            ray.get(actor_manager.ready.remote(), timeout=2700)
            cleanup.callback(lambda: ray.get(actor_manager.shutdown.remote(), timeout=45))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
