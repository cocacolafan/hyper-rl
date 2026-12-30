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
"""CPU tests for SGLang Router startup and cleanup."""

import unittest
from unittest.mock import patch

from hyper_rl.ray.rollout import router


class TestRouter(unittest.TestCase):
    """Exercise the router lifecycle without listening on a real port."""

    def setUp(self) -> None:
        self.router = router.SGLangRouter("127.0.0.1")
        sockets = patch.object(router.socket, "socket")
        sockets.start().return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 8123)
        self.addCleanup(sockets.stop)
        context = patch.object(router.multiprocessing, "get_context")
        self.process_factory = context.start().return_value.Process
        self.addCleanup(context.stop)
        self.process = self.process_factory.return_value
        self.process.exitcode = None
        self.process.is_alive.side_effect = [True, False, False]
        for name in ("RouterArgs", "launch_router"):
            dependency = patch.object(router, name)
            dependency.start()
            self.addCleanup(dependency.stop)

    def test_empty_registry_is_ready(self) -> None:
        with patch.object(router, "HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"workers":[]}'
            self.assertEqual(self.router.start(), "http://127.0.0.1:8123")
            router.RouterArgs.assert_called_once_with(host="127.0.0.1", port=8123, policy="cache_aware")
            self.process_factory.assert_called_once_with(
                target=router.launch_router, args=(router.RouterArgs.return_value,), daemon=True,
            )
            self.process.start.assert_called_once()
            connection.return_value.request.assert_called_once_with("GET", "/workers")
        self.router.shutdown()
        self.router.shutdown()
        self.process.terminate.assert_called_once()

    def test_startup_timeout_kills_unresponsive_process(self) -> None:
        self.process.is_alive.side_effect = [True, True, False]
        with self.assertRaises(TimeoutError):
            self.router.start(timeout=0)
        self.process.kill.assert_called_once()
        self.assertIsNone(self.router.process)

    def test_early_exit(self) -> None:
        self.process.exitcode = 1
        self.process.is_alive.side_effect = [False, False, False]
        with self.assertRaisesRegex(RuntimeError, "exited with code 1"):
            self.router.start()
        self.process.join.assert_called_once_with(timeout=5)

    def test_registration_requires_all_healthy_replicas(self) -> None:
        urls = ["http://a:8000", "http://b:8000"]
        with patch.object(router, "HTTPConnection") as connection, patch.object(
            self.router, "_workers"
        ) as registry, patch.object(router.time, "sleep"):
            connection.return_value.getresponse.return_value.status = 202
            registry.side_effect = [
                [{"url": urls[0], "is_healthy": True}, {"url": urls[1], "is_healthy": False}],
                [{"url": url, "is_healthy": True} for url in urls],
            ]
            self.router.register(urls)
            self.assertEqual(registry.call_count, 2)
            self.assertEqual(connection.return_value.request.call_count, 2)
