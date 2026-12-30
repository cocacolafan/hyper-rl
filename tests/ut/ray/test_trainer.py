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
"""Verify the rank-wide algorithm schedule without a data transport or devices."""

import unittest
from unittest.mock import Mock, call

from hyper_rl.ray.actor.trainer import build_trainer
from hyper_rl.ray.actor.trainer.base import TrainingGroup


class TestTrainer(unittest.TestCase):
    """Check ordering through the same group interface used by both trainers."""

    def setUp(self) -> None:
        self.config = {"algorithm": {"name": "ppo"}, "train": {}}
        self.group = Mock(spec=TrainingGroup)
        self.group.update.side_effect = lambda role: {"role": role}

    def test_ppo_with_reference(self) -> None:
        trainer = build_trainer(self.config, ("actor", "reference", "critic"))
        metrics = trainer.train_step(self.group)
        self.assertEqual(metrics["critic"], {"role": "critic"})
        self.assertEqual(self.group.mock_calls, [
            call.switch_model("reference"), call.compute_log_probs("reference"),
            call.switch_model("critic"), call.compute_values(), call.prepare_targets(),
            call.switch_model("actor"), call.update("actor"),
            call.switch_model("critic"), call.update("critic"), call.switch_model(None),
        ])

    def test_pure_and_mixed_opd(self) -> None:
        for mixed in (False, True):
            self.group.reset_mock()
            self.config["distillation"] = {
                "enabled": True, "loss": {"use_task_rewards": mixed},
                "teachers": {"a": {"model_path": "/teacher", "max_model_len": 128}},
            }
            roles = ("actor", "critic", "teacher:a") if mixed else ("actor", "teacher:a")
            trainer = build_trainer(self.config, roles)
            metrics = trainer.train_step(self.group)
            self.assertEqual(self.group.compute_log_probs.call_args_list, [call("teacher:a"), call("actor")])
            self.assertEqual(self.group.compute_values.called, mixed)
            self.assertEqual("critic" in metrics, mixed)

    def test_failed_switch_stops_schedule(self) -> None:
        self.config["train"]["old_log_prob_source"] = "actor"
        trainer = build_trainer(self.config, ("actor", "critic"))
        self.group.switch_model.side_effect = RuntimeError("rank mismatch")
        with self.assertRaisesRegex(RuntimeError, "rank mismatch"):
            trainer.train_step(self.group)
        self.group.switch_model.assert_called_once_with("actor")
        self.group.update.assert_not_called()
