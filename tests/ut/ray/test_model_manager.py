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
"""CPU-only tests for rank-local model lifetimes."""

from dataclasses import dataclass
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, Mock, call, patch

import yaml

from hyper_rl.distillation.config import parse_distillation_config

from hyper_rl.ray.actor.model_manager import ModelManager
from hyper_rl.ray.actor.models.base import BaseModel


class TestModelManager(unittest.TestCase):
    """Check switching and teardown without starting a training process."""

    def setUp(self) -> None:
        self.runtime = Mock()
        self.manager = ModelManager({}, self.runtime)
        self.actor = Mock(spec=BaseModel)
        self.teacher = Mock(spec=BaseModel)
        self.factory = Mock(side_effect=[self.actor, self.teacher])

    def test_switch_preserves_shared_runtime(self) -> None:
        events = Mock()
        events.attach_mock(self.actor, "actor")
        events.attach_mock(self.teacher, "teacher")
        self.manager.register("actor", self.factory)
        self.manager.register("teacher", self.factory)
        self.assertEqual(self.factory.call_args_list, [call({}, self.runtime)] * 2)
        self.assertIs(self.manager.activate("actor"), self.actor)
        self.manager.activate("actor")
        self.manager.activate("teacher")
        self.manager.offload()
        self.manager.shutdown()
        self.manager.shutdown()
        self.assertEqual(events.mock_calls, [
            call.actor.build(), call.actor.offload(), call.teacher.build(), call.teacher.offload(),
            call.actor.reload(), call.actor.offload(), call.teacher.reload(), call.teacher.offload(),
            call.teacher.close(), call.actor.close(),
        ])
        self.runtime.shutdown.assert_not_called()

    def test_invalid_role_preserves_active_model(self) -> None:
        self.manager.register("actor", self.factory)
        self.manager.activate("actor")
        with self.assertRaises(ValueError):
            self.manager.register("actor", self.factory)
        with self.assertRaises(KeyError):
            self.manager.activate("missing")
        self.assertEqual(self.manager.active_role, "actor")
        self.actor.offload.assert_called_once()

    def test_failed_build_releases_partial_state(self) -> None:
        self.actor.build.side_effect = RuntimeError("build failed")
        with self.assertRaisesRegex(RuntimeError, "build failed"):
            self.manager.register("actor", self.factory)
        self.actor.close.assert_called_once()
        self.assertFalse(self.manager.models)

    def test_failed_reload_does_not_mark_role_active(self) -> None:
        self.manager.register("actor", self.factory)
        self.actor.reload.side_effect = RuntimeError("reload failed")
        with self.assertRaisesRegex(RuntimeError, "reload failed"):
            self.manager.activate("actor")
        self.assertIsNone(self.manager.active_role)
        self.manager.shutdown()
        self.actor.close.assert_called_once()


@dataclass
class FakeSetup:
    mesh_context: object
    strategy_config: object = None


class TestTrainingRoles(unittest.TestCase):
    """Use real recipe selection with stubbed device and weight operations."""

    def setUp(self) -> None:
        recipe = Path(__file__).resolve().parents[3] / "hyper_rl/ray/qwen3_4b_gsm8k_ppo.yaml"
        self.config = yaml.safe_load(recipe.read_text(encoding="utf-8"))
        self.runtime = Mock(setup=FakeSetup(object()))
        self.manager = ModelManager(self.config, self.runtime)
        modules = {name: MagicMock() for name in (
            "torch", "hyper_parallel", "hyper_parallel.trainer.config", "hyper_rl.config.resolve",
            "hyper_rl.ray.actor.distributed", "hyper_rl.workers.engine.model", "hyper_rl.workers.engine.offload",
            "hyper_rl.workers.engine.optimizer", "hyper_rl.workers.engine.residency",
        )}
        self.build = modules["hyper_rl.workers.engine.model"].build_role_model
        self.optimizer = modules["hyper_rl.workers.engine.optimizer"].build_role_optimizer
        self.optimizer.side_effect = lambda *_: (Mock(), Mock())
        self.resolve = modules["hyper_rl.config.resolve"].build_runtime_config
        self.storage = modules["hyper_rl.workers.engine.offload"].TrainingStateOffload
        self.storage.side_effect = lambda _: Mock(offloaded=False)
        overrides = patch.dict(sys.modules, modules)
        overrides.start()
        self.addCleanup(overrides.stop)
        sys.modules.pop("hyper_rl.ray.actor.models.roles", None)

    def test_ppo_builds_two_optimizers_and_frozen_reference(self) -> None:
        self.assertEqual(self.manager.init_models(), ("actor", "reference", "critic"))
        self.assertEqual([c.kwargs["frozen"] for c in self.build.call_args_list], [False, True, False])
        self.assertEqual(self.optimizer.call_count, 2)
        self.assertEqual(self.storage.call_count, 3)
        self.resolve.assert_any_call(self.config, critic=True)
        for entry in self.build.call_args_list:
            self.assertIs(entry.args[1].mesh_context, self.runtime.setup.mesh_context)
        self.assertIsNone(self.manager.models["reference"].optimizer)
        self.assertIsNot(self.manager.models["actor"].optimizer, self.manager.models["critic"].optimizer)

    def test_pure_opd_loads_local_teachers_in_key_order(self) -> None:
        self.config["distillation"] = {
            "enabled": True, "loss": {"use_task_rewards": False},
            "teachers": {key: {"model_path": "/" + key, "max_model_len": 512} for key in ("b", "a")},
        }
        with self.assertRaisesRegex(ValueError, "endpoint"):
            parse_distillation_config(self.config["distillation"])
        with patch("hyper_rl.distillation.config.tokenizer_identity", return_value=("same", b"", b"")):
            self.assertEqual(self.manager.init_models(), ("actor", "teacher:a", "teacher:b"))
        self.assertEqual(self.optimizer.call_count, 1)
        self.assertEqual([c.args[0]["model"]["weights_path"] for c in self.resolve.call_args_list], ["/a", "/b"])
        self.assertEqual([c.kwargs["frozen"] for c in self.build.call_args_list], [False, True, True])

    def test_build_error_releases_preceding_roles(self) -> None:
        self.build.side_effect = [Mock(), RuntimeError("reference failed")]
        with self.assertRaisesRegex(RuntimeError, "reference failed"):
            self.manager.init_models()
        self.assertFalse(self.manager.models)
