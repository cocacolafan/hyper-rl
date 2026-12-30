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
"""One Ray-managed SGLang HTTP replica per group of local NPUs."""

from http.client import HTTPConnection, HTTPException
import multiprocessing
from multiprocessing.process import BaseProcess
import os
import signal
import socket
from typing import Any, Mapping

import ray

from hyper_rl.config.schema import _positive_integer, required_mapping
from hyper_rl.ray.placement_group import RolePlacement


def server_options(config: Mapping[str, Any]) -> dict[str, Any]:
    """Build the device-local SGLang options before allocating any workers."""
    model = required_mapping(config, "model")
    rollout = required_mapping(config, "rollout")
    options = required_mapping(rollout, "sglang")
    unsupported = set(options) - {"tp_size", "dp_size", "dtype", "mem_fraction_static", "context_length"}
    if unsupported:
        raise ValueError(f"Unsupported rollout.sglang fields: {sorted(unsupported)}")
    width = _positive_integer(rollout, "npus_per_replica", "rollout")
    tp = _positive_integer(options, "tp_size", "rollout.sglang")
    dp = _positive_integer(options, "dp_size", "rollout.sglang")
    if tp * dp != width:
        raise ValueError("rollout.npus_per_replica must equal sglang.tp_size * sglang.dp_size")
    return dict(
        options, model_path=model["weights_path"], tokenizer_path=model.get("tokenizer_path"),
        device="npu", base_gpu_id=0, use_ray=False,
    )


def _run_server(options: dict[str, Any], npu_ids: tuple[int, ...]) -> None:
    """Isolate the server and its scheduler children in a dedicated process group."""
    os.setsid()
    # Map the PG-assigned devices to local ordinals before importing SGLang.
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(map(str, npu_ids))
    # Load the optional accelerator runtime only inside the spawned server.
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import ServerArgs

    load_plugins()
    run_server(ServerArgs(**options))


@ray.remote(num_cpus=1, resources={"NPU": 1})
class SGLangEngine:
    """Manage one server without running its blocking event loop in the Ray actor."""

    def __init__(self, replica_id: int, placement: RolePlacement) -> None:
        self.replica_id = replica_id
        self.host = ray.util.get_node_ip_address()
        self.npu_ids = placement.rank_to_npu_id
        assigned = ray.get_runtime_context().get_accelerator_ids().get("NPU", [])
        if self.host != placement.rank_to_node_ip[0] or [int(device) for device in assigned] != [self.npu_ids[0]]:
            raise RuntimeError(
                f"Replica {replica_id} expected first bundle on {placement.rank_to_node_ip[0]} "
                f"NPU {self.npu_ids[0]}, got {self.host} devices {assigned}"
            )
        self.process: BaseProcess | None = None
        self.port = 0
        self.node_rank = 0
        self._dist_socket: socket.socket | None = None

    def reserve_dist_address(self) -> str:
        """Hold a rendezvous port on the leader until its HTTP port is selected."""
        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        self._dist_socket = socket.socket(family)
        self._dist_socket.bind((self.host, 0))
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{host}:{self._dist_socket.getsockname()[1]}"

    def start(self, options: dict[str, Any], dist_init_addr: str | None) -> str | None:
        """Launch a non-daemonic server so SGLang can spawn its own schedulers."""
        if self.process is not None:
            raise RuntimeError("SGLang server already started")
        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        with socket.socket(family) as sock:
            sock.bind((self.host, 0))
            self.port = sock.getsockname()[1]
        args = dict(options, host=self.host, port=self.port)
        self.node_rank = options["node_rank"]
        if dist_init_addr is not None:
            args["dist_init_addr"] = dist_init_addr
        if self._dist_socket is not None:
            self._dist_socket.close()
            self._dist_socket = None
        process = multiprocessing.get_context("spawn").Process(
            target=_run_server, args=(args, self.npu_ids), daemon=False,
        )
        process.start()
        self.process = process
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}" if self.node_rank == 0 else None

    def ready(self) -> bool:
        """Check model readiness without blocking shutdown during model loading."""
        if self.process is None or self.process.exitcode is not None:
            status = self.process.exitcode if self.process else None
            raise RuntimeError(f"SGLang engine {self.replica_id} is not running, exit code {status}")
        if self.node_rank != 0:
            return True
        connection = HTTPConnection(self.host, self.port, timeout=1)
        try:
            connection.request("GET", "/ready")
            return connection.getresponse().status == 200
        except (OSError, HTTPException):
            return False
        finally:
            connection.close()

    def shutdown(self) -> None:
        """Stop the HTTP server and any remaining scheduler processes."""
        if self._dist_socket is not None:
            self._dist_socket.close()
            self._dist_socket = None
        process = self.process
        if process is None:
            return
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            if process.is_alive():
                process.kill()
        process.join(timeout=5)
        process.close()
        self.process = None
