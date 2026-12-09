# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Trusted, process-local caller for one UMBP-enabled offline LLM."""

from typing import TYPE_CHECKING

from vllm.inputs import PromptType
from vllm.outputs import RequestOutput
from vllm.renderers.inputs.preprocess import prompt_to_seq
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.core_client import SyncMPClient

if TYPE_CHECKING:
    from vllm import LLM


class UMBPRetentionCaller:
    """Keep this caller alongside the LLM that opened a branch instance."""

    def __init__(self, llm: "LLM") -> None:
        engine = llm.llm_engine
        core = engine.engine_core
        if (
            engine.vllm_config.parallel_config.data_parallel_size != 1
            or not isinstance(core, SyncMPClient)
            or len(core.engine_ranks_managed) != 1
        ):
            raise ValueError("UMBP retention requires one local synchronous EngineCore")
        self._llm = llm
        self._core = core

    def open(self) -> dict[str, str]:
        return self._core.call_utility("umbp_retention_control", "open")

    def generate(
        self,
        prompt: PromptType,
        params: SamplingParams,
        instance: str,
        revision: int,
        lease_ms: int,
    ) -> RequestOutput:
        if params.n != 1 or len(prompt_to_seq(prompt)) != 1:
            raise ValueError(
                "UMBP retention requires one prompt and one sample per revision"
            )
        turn = params.clone()
        extra = dict(turn.extra_args or {})
        transfer = dict(extra.get("kv_transfer_params") or {})
        transfer["umbp_retention"] = {
            "instance": instance,
            "revision": revision,
            "lease_ms": lease_ms,
        }
        turn.extra_args = {**extra, "kv_transfer_params": transfer}
        return self._llm.generate(prompt, turn, use_tqdm=False)[0]

    def retry_replace(self, instance: str, revision: int) -> dict[str, str]:
        return self._core.call_utility(
            "umbp_retention_control", "retry_replace", instance, revision
        )

    def end(self, instance: str, revision: int) -> dict[str, str]:
        return self._core.call_utility(
            "umbp_retention_control", "end", instance, revision
        )
