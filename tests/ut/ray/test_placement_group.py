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
"""CPU contracts for Ray rank allocation."""

import sys
import unittest
from unittest.mock import ANY, Mock, call, patch

NODE = "10.0.0.2"

ray_stub = Mock()
ray_stub.remote.return_value.side_effect = lambda cls: cls

with patch.dict(sys.modules, {"ray": ray_stub, "ray.util.scheduling_strategies": Mock()}):
    from hyper_rl.ray import placement_group, worker
    from hyper_rl.ray.actor_manager import ActorManager, ActorWorker
    from hyper_rl.ray.config import RayResources
    from hyper_rl.ray.placement_group import assign_roles, create_placement
    from hyper_rl.ray.rollout import manager, replica
    from hyper_rl.ray.rollout.manager import RolloutManager


class TestPlacement(unittest.TestCase):
    """Verify scheduling without requiring Ray or physical NPUs."""

    def setUp(self) -> None:
        self.config = {
            "model": {"weights_path": "/model"},
            "rollout": {"engine": "sglang", "num_replicas": 1, "npus_per_replica": 1,
                        "sglang": {"tp_size": 1, "dp_size": 1}},
        }
        engine = patch.object(replica, "SGLangEngine")
        self.engine = engine.start()
        self.addCleanup(engine.stop)
        router = patch.object(manager, "SGLangRouter")
        self.router = router.start().return_value
        self.addCleanup(router.stop)
        self.ray = Mock()
        self.group = self.ray.util.placement_group.return_value
        self.strategy = self.ray.util.scheduling_strategies.PlacementGroupSchedulingStrategy
        strategy = patch.object(placement_group, "PlacementGroupSchedulingStrategy", self.strategy)
        strategy.start()
        self.addCleanup(strategy.stop)
        self.actor = self.ray.remote.return_value.return_value
        probe = patch.object(placement_group, "InfoActor")
        self.info_actor = probe.start()
        self.addCleanup(probe.stop)
        for module in (placement_group, worker, manager, replica):
            patcher = patch.object(module, "ray", self.ray)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_shared_bundles_have_independent_workers(self) -> None:
        self.config["rollout"]["num_replicas"] = 2
        self.ray.get.side_effect = [None, [(NODE, 10), (NODE, 2)], ["a", "b"], [True, True],
                                    [(NODE, 2, 13), (NODE, 10, 14)], [None, None]]
        self.engine.options.return_value.remote.side_effect = [Mock(), Mock()]
        with create_placement(RayResources(2, 2, True)) as placement:
            self.assertEqual(placement.actor.rank_to_bundle_id, (1, 0))
            self.assertEqual(placement.actor.rank_to_npu_id, (2, 10))
            self.assertEqual(self.info_actor.options.call_count, 2)
            self.assertEqual(self.ray.kill.call_count, 2)
            self.assertIs(placement.actor, placement.rollout)
            self.ray.remote.assert_not_called()
            rollout = RolloutManager(self.config, placement.rollout)
            actor = ActorManager(placement.actor)
            rollout.start()
            actor.start()
            self.assertTrue(set(actor.workers).isdisjoint(r.engines[0] for r in rollout.replicas))
            self.ray.remote.return_value.assert_called_once_with(ActorWorker)
            self.assertEqual(self.engine.options.return_value.remote.call_args_list, [call(0, ANY), call(1, ANY)])
            self.assertEqual(self.strategy.call_args_list, [
                call(placement_group=self.group, placement_group_bundle_index=i) for i in (0, 1, 1, 0, 1, 0)
            ])
            with self.assertRaisesRegex(RuntimeError, "already started"):
                actor.start()
            handles = [r.engines[0] for r in rollout.get_replicas()]
            with self.assertRaisesRegex(RuntimeError, "already started"):
                rollout.start()
            rollout.shutdown()
            rollout.shutdown()
            self.ray.kill.assert_has_calls([call(handle) for handle in reversed(handles)])
            with self.assertRaisesRegex(RuntimeError, "not running"):
                rollout.get_replicas()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                rollout.start()
            self.ray.util.remove_placement_group.assert_not_called()
        self.ray.util.remove_placement_group.assert_called_once_with(self.group)

    def test_pending_group_is_removed_on_timeout(self) -> None:
        self.ray.get.side_effect = TimeoutError
        with self.assertRaises(TimeoutError), create_placement(RayResources(2, 2, True)):
            self.fail("Pending workers cannot enter the driver loop")
        self.ray.remote.assert_not_called()
        self.ray.util.remove_placement_group.assert_called_once_with(self.group)

    def test_multiple_nodes_reuse_local_npu_ids(self) -> None:
        other = "10.0.0.10"
        self.ray.get.side_effect = [None, [(other, 0), (NODE, 1), (NODE, 0), (other, 1)]]
        with create_placement(RayResources(2, 2, False)) as placement:
            self.assertEqual(placement.actor.rank_to_bundle_id, (2, 1))
            self.assertEqual(placement.rollout.rank_to_bundle_id, (0, 3))
            self.assertEqual(placement.actor.rank_to_node_ip, (NODE, NODE))
            self.assertEqual(placement.rollout.rank_to_node_ip, (other, other))
            self.assertEqual(placement.rollout.rank_to_npu_id, (0, 1))
        self.assertEqual(self.ray.util.placement_group.call_args.kwargs["strategy"], "PACK")

    def test_duplicate_device_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "distinct NPU"):
            assign_roles(RayResources(2, 2, True), self.group, [(NODE, 1), (NODE, 1)])

    def test_disjoint_role_ranks(self) -> None:
        placement = assign_roles(RayResources(2, 1, False), self.group, [(NODE, 10), (NODE, 3), (NODE, 6)])
        self.assertEqual(placement.actor.rank_to_bundle_id, (1, 2))
        self.assertEqual(placement.rollout.rank_to_bundle_id, (0,))
        self.ray.get.side_effect = [["url"], [True], [(NODE, 3, 12), (NODE, 6, 13)]]
        RolloutManager(self.config, placement.rollout).start()
        ActorManager(placement.actor).start()
        self.assertEqual(self.engine.options.call_args.kwargs["resources"], {"NPU": 1})
        self.assertEqual(self.actor.options.return_value.remote.call_args_list, [call(0, 2), call(1, 2)])

    def test_worker_mismatch_releases_entire_group(self) -> None:
        self.ray.get.side_effect = [None, [(NODE, 2)], ["url"], [True], [(NODE, 3, 12)]]
        with self.assertRaisesRegex(RuntimeError, "expected NPU"), create_placement(RayResources(1, 1, True)) as pg:
            RolloutManager(self.config, pg.rollout).start()
            ActorManager(pg.actor).start()
        self.ray.util.remove_placement_group.assert_called_once_with(self.group)

    def test_probe_timeout_releases_actors(self) -> None:
        self.ray.get.side_effect = [None, TimeoutError]
        probes = [Mock(), Mock()]
        self.info_actor.options.return_value.remote.side_effect = probes
        with self.assertRaises(TimeoutError), create_placement(RayResources(2, 2, True)):
            self.fail("Incomplete probes cannot produce a placement")
        self.assertEqual(self.ray.kill.call_args_list, [call(actor) for actor in probes])
        self.ray.util.remove_placement_group.assert_called_once_with(self.group)

    def test_sglang_startup_and_shutdown(self) -> None:
        config = self.config
        placement = assign_roles(RayResources(1, 1, True), self.group, [(NODE, 2)])
        rollout = RolloutManager(config, placement.rollout)
        engine = Mock()
        self.ray.get.side_effect = [["http://engine"], [True], [None]]
        self.engine.options.return_value.remote.return_value = engine
        rollout.start()
        self.assertEqual(self.engine.options.call_args.kwargs["resources"], {"NPU": 0.5})
        options = engine.start.remote.call_args.args[0]
        self.assertEqual(options["device"], "npu")
        self.assertEqual(options["base_gpu_id"], 0)
        self.assertFalse(options["use_ray"])
        self.router.register.assert_not_called()
        rollout.shutdown()
        engine.shutdown.remote.assert_called_once()
        self.router.start.assert_not_called()

    def test_unsupported_tp_before_router_start(self) -> None:
        config = self.config
        config["rollout"]["sglang"]["tp_size"] = 2
        placement = assign_roles(RayResources(1, 1, True), self.group, [(NODE, 2)])
        with patch.object(manager, "SGLangRouter") as router, self.assertRaisesRegex(ValueError, "tp_size"):
            RolloutManager(config, placement.rollout).start()
        router.assert_not_called()

    def test_two_replicas_with_two_devices_each(self) -> None:
        other = "10.0.0.10"
        pg = assign_roles(RayResources(4, 4, True), self.group, [(other, 3), (NODE, 2), (other, 0), (NODE, 1)])
        self.config["rollout"].update(num_replicas=2, npus_per_replica=2)
        self.config["rollout"]["sglang"]["tp_size"] = 2
        self.ray.get.side_effect = [["a", "b"], [True, True]]
        rollout = RolloutManager(self.config, pg.rollout)
        rollout.start()
        replicas = [c.args[1] for c in self.engine.options.return_value.remote.call_args_list]
        self.assertEqual([p.rank_to_bundle_id for p in replicas], [(3, 1), (2, 0)])
        self.assertEqual([p.rank_to_npu_id for p in replicas], [(1, 2), (0, 3)])
        self.assertEqual(len(rollout.get_replicas()), 2)
        self.assertEqual(self.engine.options.call_count, 2)
        self.assertEqual(self.strategy.call_args_list, [
            call(placement_group=self.group, placement_group_bundle_index=i) for i in (3, 2)
        ])
        self.info_actor.options.assert_not_called()
        for invocation in self.engine.options.call_args_list:
            env = invocation.kwargs["runtime_env"]["env_vars"]
            self.assertEqual(env["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"], "1")
        self.router.register.assert_called_once_with(["a", "b"])

    def test_invalid_replica_layout(self) -> None:
        pg = assign_roles(RayResources(2, 2, True), self.group, [(NODE, 0), ("10.0.0.10", 0)])
        with self.assertRaisesRegex(ValueError, "rollout_num_npus"):
            RolloutManager(self.config, pg.rollout).start()
        self.config["rollout"]["npus_per_replica"] = 2
        self.config["rollout"]["sglang"]["dp_size"] = 2
        with self.assertRaisesRegex(ValueError, "dp_size=1"):
            RolloutManager(self.config, pg.rollout).start()
        self.engine.options.assert_not_called()

    def test_single_replica_with_internal_dp(self) -> None:
        pg = assign_roles(RayResources(2, 2, True), self.group, [(NODE, 3), (NODE, 0)])
        self.config["rollout"]["npus_per_replica"] = 2
        self.config["rollout"]["sglang"]["dp_size"] = 2
        self.ray.get.side_effect = [["http://one"], [True]]
        rollout = RolloutManager(self.config, pg.rollout)
        self.assertEqual(rollout.start(), "http://one")
        self.engine.options.return_value.remote.assert_called_once_with(0, pg.rollout)
        engine = rollout.get_replicas()[0].engines[0]
        self.assertEqual(engine.start.remote.call_args.args[0]["dp_size"], 2)
        self.router.start.assert_not_called()

    def test_two_distributed_replicas(self) -> None:
        locations = [(f"10.0.0.{node}", device) for node in range(1, 5) for device in (0, 1)]
        pg = assign_roles(RayResources(8, 8, True), self.group, locations)
        self.config["rollout"].update(num_replicas=2, npus_per_replica=4)
        self.config["rollout"]["sglang"]["tp_size"] = 4
        engines = [Mock() for _ in range(4)]
        self.engine.options.return_value.remote.side_effect = engines
        self.ray.get.side_effect = [["a", None, "b", None], [True] * 4, [None] * 4]
        rollout = RolloutManager(self.config, pg.rollout)
        rollout.start()
        self.assertEqual([len(r.engines) for r in rollout.replicas], [2, 2])
        for i, engine in enumerate(engines):
            args, addr = engine.start.remote.call_args.args
            self.assertEqual((args["nnodes"], args["node_rank"], args["tp_size"]), (2, i % 2, 4))
            self.assertIs(addr, engines[i - i % 2].reserve_dist_address.remote.return_value)
            node = self.engine.options.return_value.remote.call_args_list[i].args[1]
            self.assertEqual(node.rank_to_npu_id, (0, 1))
            engine.ready.remote.assert_called_once()
        self.router.register.assert_called_once_with(["a", "b"])
        rollout.shutdown()
        for engine in engines:
            engine.shutdown.remote.assert_called_once()

    def test_uneven_nodes_rejected(self) -> None:
        locations = [(NODE, 0), (NODE, 1), (NODE, 2), ("10.0.0.10", 0)]
        pg = assign_roles(RayResources(4, 4, True), self.group, locations)
        self.config["rollout"].update(npus_per_replica=4)
        self.config["rollout"]["sglang"]["tp_size"] = 4
        with self.assertRaisesRegex(ValueError, "equal NPU"):
            RolloutManager(self.config, pg.rollout).start()
        self.engine.options.assert_not_called()
