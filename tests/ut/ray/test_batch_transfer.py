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
"""Exercise producer, nested references and rank-local consumers without a cluster."""

from contextlib import nullcontext
from dataclasses import replace
from importlib.util import find_spec
from io import BytesIO
import json
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import MagicMock, Mock, patch


class LocalRay:
    """Resolve only direct task arguments, like Ray's top-level dependency handling."""

    class ObjectRef:
        """Opaque key for a stored value."""

    def __init__(self) -> None:
        self.store = {}
        self.reads = []

    def put(self, value):
        ref = self.ObjectRef()
        self.store[ref] = value
        return ref

    def get(self, ref, timeout=None):
        if isinstance(ref, list):
            return [self.get(item) for item in ref]
        self.reads.append(ref)
        return self.store[ref]

    def handle(self, instance):
        def method(name):
            def remote(*args):
                resolved = [self.get(arg) if isinstance(arg, self.ObjectRef) else arg for arg in args]
                return self.put(getattr(instance, name)(*resolved))
            return SimpleNamespace(remote=remote)
        return type("Handle", (), {"__getattr__": lambda _, key: method(key)})()


stub = Mock()
stub.remote.return_value.side_effect = lambda cls: cls
with patch.dict(sys.modules, {
    "ray": stub, "ray.util.scheduling_strategies": Mock(),
    "sglang_router.launch_router": Mock(), "sglang_router.router_args": Mock(),
}):
    from hyper_rl.ray import main
    from hyper_rl.ray.actor import manager as actor, worker
    from hyper_rl.ray.data import batch_builder, contracts
    from hyper_rl.ray.rollout import generation, manager as rollout


def make_samples(groups: str) -> tuple[contracts.Sample, ...]:
    return tuple(contracts.Sample(key, i, [5, 6, 8], 1, [-0.5], False, reward=1.0)
                 for i, key in enumerate(groups))


class TestBatchTransfer(unittest.TestCase):
    """Check the complete handoff with two DP ranks and two peers per rank."""

    def setUp(self) -> None:
        self.ray = LocalRay()
        for module in (main, actor, worker, rollout, batch_builder, contracts):
            override = patch.object(module, "ray", self.ray)
            override.start()
            self.addCleanup(override.stop)
        config = {"train": {"accelerator": {"dp_shard": 2, "cp": 2}}}
        self.producer = rollout.RolloutManager(config, Mock())
        self.group = actor.ActorManager.__new__(actor.ActorManager)
        self.group.active_batch_id = None
        self.group.last_batch_id = -1
        self.group.policy_version = 3
        self.group.max_policy_lag_updates = 0
        self.producer._get_prompts = Mock(return_value=("A", "B"))
        self.producer.generator = Mock()
        self.producer.reward = Mock()
        self.producer.reward.score.side_effect = lambda prompts, rows: rows
        self.producer.policy_version = 3
        self.group.dp_size = 2
        self.workers = [worker.ActorWorker(rank, 4) for rank in range(4)]
        for rank, peer in enumerate(self.workers):
            peer.runtime = SimpleNamespace(mesh=SimpleNamespace(dp_size=2, dp_rank=rank // 2))
        self.group.workers = [self.ray.handle(peer) for peer in self.workers]

    def test_handoff_and_release(self) -> None:
        source, target = self.ray.handle(self.producer), self.ray.handle(self.group)
        self.producer.generator.generate = Mock(return_value=make_samples("ABCDABCD"))
        batch_ref = source.generate.remote(5)
        self.ray.get(target.prepare_batch.remote(batch_ref))
        ref = self.producer.pending_batch
        self.assertEqual((ref.batch_id, ref.policy_version, ref.num_samples, ref.dp_size), (5, 3, 8, 2))
        for rank, peer in enumerate(self.workers):
            shard = ref.shard_for_rank(rank // 2)
            self.assertEqual(self.ray.reads.count(shard), 2)
            self.assertIs(peer.batch, self.ray.store[shard])
            self.assertEqual("".join(row.prompt_id for row in peer.batch.samples), "AACC" if rank < 2 else "BBDD")
        self.producer.stop_engines()
        self.assertIs(self.producer.pending_batch, ref)
        with self.assertRaises(RuntimeError):
            self.producer.generate(6)
        with self.assertRaises(ValueError):
            self.producer.training_completed(6)
        self.ray.get(target.finish_batch.remote(5))
        self.ray.get(source.training_completed.remote(5))
        self.assertIsNone(self.producer.pending_batch)
        self.assertTrue(all(peer.batch is None for peer in self.workers))
        with self.assertRaises(ValueError):
            self.group.prepare_batch(ref)

    def test_driver_uses_independent_versions(self) -> None:
        source, target = self.ray.handle(self.producer), self.ray.handle(self.group)
        self.producer.generator.generate.return_value = make_samples("AB")

        def train_step(batch_id):
            self.assertEqual(self.group.active_batch_id, batch_id)
            self.assertEqual(self.producer.pending_batch.batch_id, batch_id)
            self.assertTrue(all(peer.batch is not None for peer in self.workers))

        self.group.train_step = train_step
        main.train(source, target, 1)
        self.assertEqual((self.group.policy_version, self.producer.policy_version), (4, 3))
        self.producer.generator.generate.assert_called_once_with(("A", "B"))
        self.producer.reward.score.assert_called_once()
        self.assertEqual(self.group.last_batch_id, 0)
        self.assertIsNone(self.producer.pending_batch)
        self.assertTrue(all(peer.batch is None for peer in self.workers))

    def test_generation_keeps_version_at_start(self) -> None:
        def generate(prompts):
            self.producer.policy_version = 4
            return make_samples("AB")

        self.producer.generator.generate = generate
        ref = self.producer.generate(0)
        self.assertEqual((ref.policy_version, ref.dp_size), (3, 2))
        self.assertEqual(self.ray.store[ref.shard_refs[0]].policy_version, 3)

    def test_failed_training_keeps_policy_version(self) -> None:
        self.producer.generator.generate = Mock(return_value=make_samples("AB"))
        self.group.train_step = Mock(side_effect=RuntimeError("update failed"))
        with self.assertRaisesRegex(RuntimeError, "update failed"):
            main.train(self.ray.handle(self.producer), self.ray.handle(self.group), 1)
        self.assertEqual((self.group.policy_version, self.producer.policy_version), (3, 3))

    def test_policy_lag_boundary(self) -> None:
        ref = batch_builder.publish_batch(make_samples("AB"), 5, 1, 2)
        for limit in (0, 1):
            self.group.max_policy_lag_updates = limit
            with self.assertRaisesRegex(ValueError, "Policy lag"):
                self.group.prepare_batch(ref)
        self.group.max_policy_lag_updates = 2
        self.group.prepare_batch(ref)
        self.assertTrue(all(peer.batch.policy_version == 1 for peer in self.workers))

    def test_invalid_lag_configuration(self) -> None:
        for value in (-1, True, 0.5):
            with self.assertRaisesRegex(ValueError, "max_policy_lag_updates"):
                actor.ActorManager({"train": {"max_policy_lag_updates": value}}, SimpleNamespace(rank_to_bundle_id=[]))

    def test_invalid_groups_and_versions(self) -> None:
        first, second = make_samples("AB")
        for batch in (make_samples("AAB"), (first,), (first, first), (first, replace(second, reward=None)),
                      (first, replace(second, response_length=2)), (first, replace(second, rollout_log_probs=[float("nan")]))):
            with self.assertRaises(ValueError):
                batch_builder.publish_batch(batch, 1, 3, 2)
        self.assertFalse(self.ray.store)
        ref = batch_builder.publish_batch(make_samples("AB"), 1, 3, 2)
        with self.assertRaises(ValueError):
            self.group.prepare_batch(replace(ref, policy_version=4))
        with self.assertRaises(ValueError):
            ref.shard_for_rank(-1)
        self.assertTrue(all(peer.batch is None for peer in self.workers))

    def test_misdirected_shard_is_rejected(self) -> None:
        ref = batch_builder.publish_batch(make_samples("AB"), 1, 3, 2)
        with self.assertRaisesRegex(ValueError, "Unexpected batch"):
            self.workers[0].prepare_batch(replace(ref, shard_refs=ref.shard_refs[::-1]))
        self.assertIsNone(self.workers[0].batch)

    def test_sglang_candidates_and_rule_rewards(self) -> None:
        generator = generation.SGLangGenerator({"rollout": {
            "num_return_sequences": 2, "max_new_tokens": 8, "temperature": 1, "top_p": 1, "top_k": 0,
        }})
        generator.endpoint = "http://localhost:30000"
        prompt = contracts.Prompt("a", [5, 6], "42")
        outputs = [
            {"text": f"#### {answer}", "output_ids": [token], "meta_info": {
                "finish_reason": {"type": "stop"}, "output_token_logprobs": [[-0.5, token, None]],
            }} for answer, token in [(42, 8), (43, 9)]
        ]
        outputs[1]["meta_info"]["finish_reason"]["type"] = "length"
        response = BytesIO(json.dumps(outputs).encode())
        with patch.object(generation, "urlopen", return_value=response) as post:
            rows = generator.generate((prompt,))
        self.assertFalse(hasattr(rows[0], "policy_version"))
        with nullcontext() if find_spec("torch") else patch.dict(sys.modules, {"torch": MagicMock()}):
            scored = rollout.RLVRReward().score((prompt,), rows)
        request = post.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:30000/generate")
        self.assertEqual(json.loads(request.data)["sampling_params"]["n"], 2)
        self.assertEqual([row.reward for row in scored], [1.0, 0.0])
        self.assertEqual(scored[0].tokens, [5, 6, 8])
        self.assertEqual(scored[0].rollout_log_probs, [-0.5])
        self.assertEqual(scored[0].response_length, 1)
        self.assertEqual([row.truncated for row in scored], [False, True])
        self.assertEqual([row.index for row in scored], [0, 1])
        self.assertEqual(scored[0].response, "")
