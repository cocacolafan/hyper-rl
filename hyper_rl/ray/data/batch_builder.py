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
"""Partition scored samples by prompt group."""

import math

import ray

from hyper_rl.ray.data.contracts import BatchRef, BatchShard, Sample


def publish_batch(samples: tuple[Sample, ...], batch_id: int, policy_version: int, dp_size: int) -> BatchRef:
    """Distribute complete prompt groups without padding or copying training tensors."""
    if not samples or type(dp_size) is not int or dp_size < 1:
        raise ValueError("Expected samples and a positive DP size")
    groups: dict[str, list[Sample]] = {}
    seen = set()
    for row in samples:
        key = (row.prompt_id, row.index)
        if key in seen:
            raise ValueError(f"Duplicate sample {key}")
        if row.reward is None or not math.isfinite(row.reward):
            raise ValueError(f"Missing or invalid reward for sample {key}")
        if not 0 < row.response_length < len(row.tokens) or len(row.rollout_log_probs) != row.response_length:
            raise ValueError(f"Invalid token alignment for sample {key}")
        if not all(math.isfinite(value) for value in row.rollout_log_probs):
            raise ValueError(f"Non-finite log probability for sample {key}")
        seen.add(key)
        groups.setdefault(row.prompt_id, []).append(row)

    shards = [[] for _ in range(dp_size)]
    for index, group in enumerate(groups.values()):
        shards[index % dp_size].extend(group)
    if len({len(shard) for shard in shards}) != 1:
        raise ValueError("Prompt groups must produce equal nonempty DP shards")
    refs = tuple(ray.put(BatchShard(batch_id, policy_version, rank, tuple(rows)))
                 for rank, rows in enumerate(shards))
    return BatchRef(batch_id, policy_version, dp_size, len(samples), refs)
