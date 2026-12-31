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
"""Rule-based scoring for single-turn GSM8K trajectories."""

from dataclasses import replace

from hyper_rl.ray.data import Prompt, Sample


class RLVRReward:
    """Verify each candidate against the matching prompt's reference answer."""

    def score(
        self, prompts: tuple[Prompt, ...], samples: tuple[Sample, ...],
    ) -> tuple[Sample, ...]:
        """Preserve candidate order and attach the GSM8K exact-match reward."""
        from hyper_rl.algorithm.reward import compute_rule_reward

        answers = {prompt.prompt_id: prompt.ground_truth for prompt in prompts}
        if len(answers) != len(prompts):
            raise ValueError("Duplicate prompt IDs in rollout batch")
        scored = []
        for row in samples:
            answer = answers.get(row.prompt_id)
            if answer is None:
                raise ValueError(f"Missing ground truth for prompt {row.prompt_id}")
            reward = float(compute_rule_reward(row.response, str(answer)))
            scored.append(replace(row, reward=reward, response=""))
        return tuple(scored)
