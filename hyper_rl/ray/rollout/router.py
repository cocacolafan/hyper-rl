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
"""SGLang Router lifecycle on the rollout manager's node."""

from http.client import HTTPConnection, HTTPException
import json
import logging
import multiprocessing
from multiprocessing.process import BaseProcess
import socket
import time

try:
    from sglang_router.launch_router import launch_router
    from sglang_router.router_args import RouterArgs
except ModuleNotFoundError as error:
    if error.name != "sglang_router":
        raise
    RouterArgs = launch_router = None


class SGLangRouter:
    """Own one local router subprocess and expose its HTTP endpoint."""

    def __init__(
        self,
        host: str,
        port: int = 0,
        policy: str = "cache_aware"
    ):
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("rollout.router.port must be an integer between 0 and 65535")
        if not isinstance(policy, str) or not policy:
            raise ValueError("rollout.router.policy must be a non-empty string")

        self.host = host
        self.port = port
        self.policy = policy
        self.process: BaseProcess | None = None

    @property
    def url(self) -> str:
        """Return the address used for registration and generation."""
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}"

    def start(self, timeout: float = 30) -> str:
        """Start the router and wait for its worker registry, even when empty."""
        if self.process is not None:
            raise RuntimeError("Router already started")
        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        with socket.socket(family) as sock:
            sock.bind((self.host, self.port))
            self.port = sock.getsockname()[1]

        if RouterArgs is None:
            raise RuntimeError("Install sglang-router to start the rollout router")

        args = RouterArgs(host=self.host, port=self.port, policy=self.policy)
        process = multiprocessing.get_context("spawn").Process(
            target=launch_router, args=(args,), daemon=True,
        )
        process.start()
        self.process = process
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                status = process.exitcode
                if status is not None:
                    raise RuntimeError(f"SGLang Router exited with code {status} at {self.url}")
                if self._workers() is not None:
                    logging.info("SGLang Router ready at %s", self.url)
                    return self.url
                time.sleep(0.2)
            raise TimeoutError(f"SGLang Router did not respond at {self.url} within {timeout}s")
        except BaseException:
            self.shutdown()
            raise

    def _workers(self) -> list[dict] | None:
        connection = HTTPConnection(self.host, self.port, timeout=1)
        try:
            connection.request("GET", "/workers")
            response = connection.getresponse()
            if response.status != 200:
                return None
            registry = json.loads(response.read())
            workers = registry.get("workers") if isinstance(registry, dict) else None
            return workers if isinstance(workers, list) else None
        except (OSError, HTTPException, ValueError):
            return None
        finally:
            connection.close()

    def shutdown(self) -> None:
        """Terminate and reap only the router started by this manager."""
        process = self.process
        if process is None:
            return
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        if process.is_alive():
            raise TimeoutError(f"Could not stop SGLang Router at {self.url}")
        process.close()
        self.process = None

    def register(self, urls: list[str], timeout: float = 30) -> None:
        """Register all replicas and wait for asynchronous router admission."""
        for url in urls:
            connection = HTTPConnection(self.host, self.port, timeout=5)
            try:
                body = json.dumps({"url": url, "worker_type": "regular"})
                connection.request("POST", "/workers", body, {"Content-Type": "application/json"})
                response = connection.getresponse()
                if not 200 <= response.status < 300:
                    raise RuntimeError(f"Router rejected {url}: {response.status} {response.read(512)!r}")
            finally:
                connection.close()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            workers = self._workers()
            if workers is not None and set(urls) == {item["url"] for item in workers if item.get("is_healthy") is True}:
                return
            time.sleep(0.5)
        raise TimeoutError(f"Router did not admit all engines: {urls}")
