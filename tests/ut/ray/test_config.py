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
"""Ray resource planning with the shared recipe loader."""

from pathlib import Path
import unittest

from hyper_rl.config.loader import load_config
from hyper_rl.ray.config import RayResources, resolve_resources


_RECIPE = Path(__file__).resolve().parents[3] / "hyper_rl/ray/qwen3_4b_gsm8k_ppo.yaml"


class TestResources(unittest.TestCase):
    """Check placement decisions before starting any workers."""

    def test_ray_section_only(self) -> None:
        resources = resolve_resources({"actor_num_npus": 2, "rollout_num_npus": 2, "colocate": True})
        self.assertEqual(resources.num_bundles, 2)

    def test_disjoint_overrides(self) -> None:
        config = load_config(str(_RECIPE), [
            "--ray.colocate=false",
            "--ray.actor_num_npus=4",
            "--ray.rollout_num_npus=1",
        ])
        resources = resolve_resources(config["ray"])
        self.assertEqual(resources, RayResources(actor_num_npus=4, rollout_num_npus=1, colocate=False))
        self.assertEqual(resources.num_bundles, 5)

    def test_invalid_ray_fields(self) -> None:
        ray_config = load_config(str(_RECIPE), [])["ray"]
        for change, error in (
            ({"actor_num_npus": True}, "positive integer"),
            ({"rollout_num_npus": 0}, "positive integer"),
            ({"actor_num_npus": 4}, "equal"),
            ({"colocate": "false"}, "true or false"),
            ({"actor_num_npu": 1}, r"Unsupported ray\.actor_num_npu\. Supported keys: actor_num_npus"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                resolve_resources({**ray_config, **change})
