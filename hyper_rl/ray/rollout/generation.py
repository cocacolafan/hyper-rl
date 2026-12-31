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
"""Single-turn generation through an SGLang server or router."""

import json
from typing import Any, Mapping
from urllib.request import Request, urlopen

from hyper_rl.config.schema import _positive_integer, required_mapping
from hyper_rl.ray.data import Prompt, Sample


class SGLangGenerator:
    """Send tokenized prompts to the endpoint owned by RolloutManager."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = config
        self.endpoint: str | None = None

    def generate(self, prompts: tuple[Prompt, ...]) -> tuple[Sample, ...]:
        """Return completions grouped in prompt order."""
        if not self.endpoint or not prompts:
            raise ValueError("Generation requires a running SGLang endpoint and nonempty prompts")
        rollout = required_mapping(self.config, "rollout")
        count = _positive_integer(rollout, "num_return_sequences", "rollout")
        params = {
            "n": count, "max_new_tokens": _positive_integer(rollout, "max_new_tokens", "rollout"),
            "temperature": rollout["temperature"],
            "top_p": rollout["top_p"], "top_k": rollout["top_k"] or -1,
            "ignore_eos": rollout.get("ignore_eos", False),
        }
        rows = []
        for prompt in prompts:
            inputs = prompt.input_ids
            if not inputs:
                raise ValueError(f"Empty input for prompt {prompt.prompt_id}")
            payload = {"input_ids": inputs, "sampling_params": params, "return_logprob": True}
            request = Request(f"{self.endpoint}/generate", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=600) as response:
                outputs = json.load(response)
            if isinstance(outputs, dict):
                outputs = [outputs]
            if len(outputs) != count:
                raise ValueError(f"Expected {count} responses for prompt {prompt.prompt_id}")
            for candidate, output in enumerate(outputs):
                rows.append(_sample(prompt.prompt_id, inputs, output, candidate))
        return tuple(rows)


def _sample(prompt_id: str, inputs: list[int], output: Mapping[str, Any], index: int) -> Sample:
    """Validate token alignment before returning a completion."""
    meta = output["meta_info"]
    reason = meta["finish_reason"]["type"]
    if reason not in ("stop", "length"):
        raise ValueError(f"Untrainable SGLang completion: {reason}")
    scores = meta["output_token_logprobs"]
    tokens = [token[1] for token in scores]
    if not tokens or output.get("output_ids", tokens) != tokens:
        raise ValueError("Missing or misaligned SGLang output token probabilities")
    return Sample(
        prompt_id=prompt_id, index=index, tokens=inputs + tokens, response_length=len(tokens),
        rollout_log_probs=[token[0] for token in scores], truncated=reason == "length", response=output["text"],
    )
