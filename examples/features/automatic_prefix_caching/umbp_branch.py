# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run complete prompt turns on one owner-bound branch of a local LLM."""

import argparse

from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.caller import (
    UMBPRetentionCaller,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--endpoint", required=True, help="Standalone owner Unix socket"
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--prompt", action="append", required=True)
    args = parser.parse_args()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        enable_prefix_caching=True,
        enforce_eager=True,
        max_model_len=512,
        gpu_memory_utilization=0.25,
        kv_transfer_config=KVTransferConfig(
            kv_connector="UMBPStoreConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"mode": "standalone", "endpoint": args.endpoint},
        ),
    )
    caller = UMBPRetentionCaller(llm)
    opened = caller.open()
    print("Open", opened["status"], flush=True)
    if opened["status"] != "APPLIED":
        raise RuntimeError(f"Branch admission failed: {opened['status']}")
    instance = opened["instance"]
    params = SamplingParams(temperature=0, max_tokens=1)
    revision = 0
    try:
        for revision, prompt in enumerate(args.prompt, start=1):
            output = caller.generate(
                prompt, params, instance, revision, lease_ms=30_000
            )
            result = output.kv_transfer_params["umbp_retention"]
            print("Turn", revision, result, output.outputs[0].text, flush=True)
            if result["status"] not in ("APPLIED", "DUPLICATE"):
                raise RuntimeError(f"Snapshot failed: {result}")
    finally:
        # The workflow owns branch termination, including a failed turn.
        end = caller.end(instance, revision + 1)
        if end["status"] == "UNAVAILABLE":
            end = caller.end(instance, revision + 1)
        print("End", end["status"], flush=True)
    if end["status"] not in ("APPLIED", "DUPLICATE"):
        raise RuntimeError(f"Branch close failed: {end}")


if __name__ == "__main__":
    main()
