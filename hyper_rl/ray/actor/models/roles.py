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
"""HyperParallel model roles constructed only inside training workers."""

from dataclasses import replace
from functools import partial
from typing import Any, Callable, Mapping

import torch
from hyper_parallel import hsdp_sync_stream
from hyper_parallel.trainer.config import normalize_distributed_setup_overrides

from hyper_rl.algorithm.distillation import compose_training_algorithm
from hyper_rl.algorithm.loss import build_algorithm
from hyper_rl.config.resolve import build_runtime_config
from hyper_rl.config.schema import required_mapping
from hyper_rl.distillation.config import TeacherConfig, parse_distillation_config, tokenizer_identity
from hyper_rl.ray.actor.distributed import DistributedRuntime
from hyper_rl.ray.actor.models.base import BaseModel
from hyper_rl.workers.engine.model import build_role_model
from hyper_rl.workers.engine.offload import TrainingStateOffload
from hyper_rl.workers.engine.optimizer import build_role_optimizer
from hyper_rl.workers.engine.residency import TrainingResidency


class HyperParallelModel(BaseModel):
    """Keep a role's optimizer and parameters together across residency changes."""

    frozen = False

    def __init__(self, config: Mapping[str, Any], runtime: DistributedRuntime) -> None:
        super().__init__(config, runtime)
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self._storage = None

    def _role_config(self) -> Any:
        return self.runtime.config

    def build(self) -> None:
        """Build the model on the worker mesh with role-specific FSDP settings."""
        if self.model is not None:
            raise RuntimeError("Model already built")
        config = self._role_config()
        setup = self.runtime.setup
        if config is not self.runtime.config:
            setup = replace(setup, strategy_config=config.fsdp_config)
            normalize_distributed_setup_overrides(setup, config)
        train = self.config["train"]
        self.model = build_role_model(
            config, setup, frozen=self.frozen,
            cpu_threads=train.get("model_init_cpu_threads"),
            token_log_probs_mode=train.get("token_log_probs_mode", "auto"),
            token_log_probs_chunk_size=train.get("token_log_probs_chunk_size", 512),
        )
        if not self.frozen:
            self.optimizer, self.scheduler = build_role_optimizer(config, self.model)
        self._storage = TrainingStateOffload([(self.model, self.optimizer)])

    def offload(self) -> None:
        """Release gathered weights before moving idle local shards to host memory."""
        if self._storage.offloaded:
            return
        TrainingResidency.reshard_model(self.model)
        hsdp_sync_stream()
        device = torch.get_device_module()
        device.synchronize()
        self._storage.offload()
        device.synchronize()
        device.empty_cache()

    def reload(self) -> None:
        """Restore the original device placement, including any FSDP CPU policy."""
        self._storage.restore()
        torch.get_device_module().synchronize()

    def close(self) -> None:
        """Drop the role's references without disturbing the shared training world."""
        self._storage = None
        self.scheduler = None
        self.optimizer = None
        self.model = None


class ActorModel(HyperParallelModel):
    """Trainable policy using the worker's resolved configuration."""


class CriticModel(HyperParallelModel):
    """Trainable value model with its own optimizer and value head."""

    def _role_config(self) -> Any:
        return build_runtime_config(self.config, critic=True)


class ReferenceModel(HyperParallelModel):
    """Frozen policy used to compute reference log probabilities."""

    frozen = True

    def _role_config(self) -> Any:
        return build_runtime_config(self.config, reference=True)


class TeacherModel(HyperParallelModel):
    """Frozen local teacher using the student's supported model builder and mesh."""

    frozen = True

    def __init__(self, config: Mapping[str, Any], runtime: DistributedRuntime, *, teacher: TeacherConfig) -> None:
        super().__init__(config, runtime)
        self.teacher = teacher

    def _role_config(self) -> Any:
        model = dict(self.config["model"], weights_path=self.teacher.model_path,
                     tokenizer_path=self.teacher.tokenizer_path)
        return build_runtime_config(dict(self.config, model=model))


def model_factories(config: Mapping[str, Any]) -> dict[str, Callable[..., BaseModel]]:
    """Resolve roles before any collective model construction."""
    distillation = parse_distillation_config(config.get("distillation"), local_teachers=True)
    task = build_algorithm(required_mapping(config, "algorithm"))
    roles = compose_training_algorithm(task, distillation).requirements.roles
    factories: dict[str, Callable[..., BaseModel]] = {"actor": ActorModel}
    if roles.reference:
        factories["reference"] = ReferenceModel
    if roles.critic:
        factories["critic"] = CriticModel
    if distillation.teachers:
        student = tokenizer_identity(config["model"]["tokenizer_path"])
        for key, teacher in sorted(distillation.teachers):
            if tokenizer_identity(teacher.tokenizer_path) != student:
                raise ValueError(f"Teacher {key} tokenizer differs from the student")
            factories[f"teacher:{key}"] = partial(TeacherModel, teacher=teacher)
    return factories
