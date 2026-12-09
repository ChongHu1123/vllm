# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the scheduler adapter against a real standalone MoRI owner."""

import os
import tempfile
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.v1.kv_connector.umbp_test_utils import standalone_server
from tests.v1.kv_connector.unit.utils import make_kv_cache_group
from vllm import SamplingParams
from vllm.config import CacheConfig, DeviceConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockIdentityCodec,
    KVLayoutDescriptor,
    RankTopology,
    UMBPNamespace,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime import (
    StandaloneRuntime,
    UMBPRuntimeConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone import (
    _StandaloneSchedulerHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler import (
    UMBPStoreConnectorScheduler,
)
from vllm.platforms import current_platform
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.request import Request, RequestStatus


@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
def test_retention_at_local_prefix_hit(tmp_path, monkeypatch, enabled):
    umbp = pytest.importorskip("mori.umbp")
    if not hasattr(umbp, "ContextRevision"):
        pytest.skip("requires MORI branch retention bindings")
    for name in tuple(os.environ):
        if name.startswith("UMBP_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("UMBP_SOFT_RETENTION", str(int(enabled)))
    with (
        tempfile.TemporaryDirectory(prefix="vllm-umbp-") as socket_dir,
        standalone_server(tmp_path, socket_dir, 64 << 20) as server,
    ):
        options = {"mode": "standalone", "endpoint": server.address}
        config = VllmConfig(
            device_config=DeviceConfig(device=current_platform.device_type or "cpu"),
            cache_config=CacheConfig(block_size=16, enable_prefix_caching=True),
            kv_transfer_config=KVTransferConfig(
                kv_connector="UMBPStoreConnector",
                kv_role="kv_consumer",
                kv_connector_extra_config=options,
            ),
        )
        spec = AttentionSpec(
            block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16
        )
        kv_config = KVCacheConfig(
            num_blocks=32,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(["a"], spec),
                make_kv_cache_group(["b"], spec),
            ],
        )
        kv_config.hash_block_size = 16
        namespace = UMBPNamespace("retention-integration")
        codec = BlockIdentityCodec(namespace)
        topology = RankTopology(tp_size=2)
        runtime = StandaloneRuntime(UMBPRuntimeConfig.from_vllm(config))
        layout = KVLayoutDescriptor((), topology)
        handle = runtime.create_scheduler_handle(namespace.value, topology, layout)
        scheduler = UMBPStoreConnectorScheduler(
            config, kv_config, handle, codec, topology
        )
        try:
            opened = scheduler.retention_control("open")
            if not enabled:
                assert opened == {"status": "UNSUPPORTED"}
                return
            # Every single core must also reject an instance utility if a DP
            # broadcaster calls it without going through the local caller.
            with monkeypatch.context() as ctx:
                ctx.setattr(config.parallel_config, "data_parallel_size", 2)
                dp_handle = runtime.create_scheduler_handle(
                    namespace.value, topology, layout
                )
                with closing(
                    UMBPStoreConnectorScheduler(
                        config, kv_config, dp_handle, codec, topology
                    )
                ) as dp_scheduler:
                    assert dp_scheduler.retention_control("open") == {
                        "status": "UNSUPPORTED"
                    }
            instance = opened["instance"]
            assert opened["status"] == "APPLIED"
            assert isinstance(handle, _StandaloneSchedulerHandle)
            assert scheduler._retention_instances is not None

            init_none_hash(sha256)
            hasher = get_request_block_hasher(16, sha256, 0)

            def request(rid, revision, branch=instance):
                return Request(
                    rid,
                    list(range(33)),
                    SamplingParams(
                        max_tokens=1,
                        extra_args={
                            "kv_transfer_params": {
                                "umbp_retention": {
                                    "instance": branch,
                                    "revision": revision,
                                    "lease_ms": 10_000,
                                }
                            }
                        },
                    ),
                    None,
                    block_hasher=hasher,
                )

            cache = KVCacheManager(kv_config, 128, 16, 16)
            warm = request("warm", 1)
            assert cache.allocate_slots(warm, 33) is not None
            cache.cache_blocks(warm, 33)
            cache.free(warm)

            hit = request("hit", 1)
            blocks, local_tokens, _ = cache.get_computed_blocks(hit)
            assert local_tokens == 32
            assert scheduler.get_num_new_matched_tokens(hit, local_tokens) == (0, False)
            assert cache.allocate_slots(hit, 1, local_tokens, blocks) is not None
            block_ids = cache.get_block_ids(hit.request_id)
            expected_keys = [
                key
                for group in (0, 1)
                for block_hash in hit.block_hashes
                for key in codec.keys_for_topology(block_hash, topology, (group,))
            ]

            def finish(req, ids=block_ids):
                req.num_computed_tokens = 33
                req.status = RequestStatus.FINISHED_LENGTH_CAPPED
                _, result = scheduler.request_finished(req, ids)
                assert result is not None
                return result["umbp_retention"]

            replace = handle.replace_context
            calls = []

            def lose_reply(context, keys, lease_ms):
                calls.append((context, tuple(keys), lease_ms))
                status = replace(context, keys, lease_ms)
                if len(calls) == 1:
                    assert status == "APPLIED"
                    raise TimeoutError("reply lost after commit")
                return status

            with monkeypatch.context() as ctx:
                ctx.setattr(handle, "replace_context", lose_reply)
                assert finish(hit) == {"status": "UNAVAILABLE", "key_count": 8}
                with monkeypatch.context() as occupied:
                    occupied.setattr(type(handle), "retention_busy", True)
                    assert scheduler.retention_control(
                        "retry_replace", instance, 1
                    ) == {"status": "BUSY"}
                    assert scheduler.retention_control(
                        "retry_replace", instance, 2
                    ) == {"status": "NO_PENDING_REPLACE"}
                    assert len(calls) == 1
                assert scheduler.retention_control("retry_replace", instance, 1) == {
                    "status": "DUPLICATE"
                }
                ctx.setattr(type(handle), "retention_busy", True)
                assert scheduler.retention_control("retry_replace", instance, 1) == {
                    "status": "NO_PENDING_REPLACE"
                }
            assert len(calls) == 2 and calls[0] == calls[1]
            assert handle.lookup(expected_keys) == [False] * 8
            identity = scheduler._retention_instances.revision(instance, 1)
            assert (
                handle.replace_context(identity, expected_keys, 10_000) == "DUPLICATE"
            )
            assert finish(request("incomplete", 2), ([1], block_ids[1])) == {
                "status": "INCOMPLETE"
            }
            next_revision = scheduler._retention_instances.revision(instance, 2)
            caps = handle._client.get_lifetime_capabilities()
            assert (
                handle.replace_context(
                    next_revision, [str(i) for i in range(caps.max_keys + 1)], 10_000
                )
                == "LIMIT"
            )
            assert (
                handle.replace_context(
                    next_revision, ["x" * (caps.max_bytes + 1)], 10_000
                )
                == "LIMIT"
            )
            assert finish(request("retry", 1))["status"] == "DUPLICATE"
            assert finish(request("renew", 2))["status"] == "APPLIED"
            assert (
                scheduler.retention_control("end", instance, 3)["status"] == "APPLIED"
            )
            assert (
                scheduler.retention_control("end", instance, 3)["status"] == "DUPLICATE"
            )
            assert finish(request("late", 4))["status"] == "ENDED"

            reopened = scheduler.retention_control("open")["instance"]
            assert reopened != instance
            assert finish(request("reopened", 1, reopened))["status"] == "APPLIED"
            assert (
                scheduler.retention_control("end", instance, 3)["status"] == "DUPLICATE"
            )
            assert (
                finish(request("reopened-retry", 1, reopened))["status"] == "DUPLICATE"
            )

            early_end = scheduler.retention_control("open")["instance"]
            assert (
                scheduler.retention_control("end", early_end, 2)["status"] == "APPLIED"
            )
            assert (
                finish(request("late-first", 1, early_end))["status"]
                == "STALE_REVISION"
            )
            assert finish(request("late-after-end", 3, early_end))["status"] == "ENDED"

            short = request("empty", 2, reopened)
            short.num_computed_tokens = 1
            short.status = RequestStatus.FINISHED_LENGTH_CAPPED
            _, result = scheduler.request_finished(short, ([], []))
            assert result is not None
            assert result["umbp_retention"] == {"status": "APPLIED", "key_count": 0}
            over = request("over-limit", 3, reopened)
            over.kv_transfer_params["umbp_retention"]["lease_ms"] = 3_600_001
            assert finish(over)["status"] == "LIMIT"
            _, result = scheduler.request_finished(short, ([], []))
            assert result is not None
            assert result["umbp_retention"]["status"] == "DUPLICATE"
            assert handle.clear()
            assert (
                scheduler.retention_control("end", reopened, 4)["status"]
                == "STALE_EPOCH"
            )
            fresh = scheduler.retention_control("open")["instance"]
            assert finish(request("new-owner", 1, fresh))["status"] == "APPLIED"
        finally:
            scheduler.close()


@pytest.mark.parametrize(("dp_size", "managed"), [(2, [0]), (1, [0, 1])])
def test_local_caller_rejects_ambiguous_engine(dp_size, managed):
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.caller import (
        UMBPRetentionCaller,
    )
    from vllm.v1.engine.core_client import SyncMPClient

    core = Mock(spec=SyncMPClient)
    core.engine_ranks_managed = managed
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=dp_size)
    )
    llm = SimpleNamespace(
        llm_engine=SimpleNamespace(vllm_config=config, engine_core=core)
    )
    with pytest.raises(ValueError, match="one local synchronous EngineCore"):
        UMBPRetentionCaller(llm)
    core.call_utility.assert_not_called()


def test_caller_rejects_fanout_before_generation():
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.caller import (
        UMBPRetentionCaller,
    )
    from vllm.v1.engine.core_client import SyncMPClient

    llm = Mock()
    llm.llm_engine.vllm_config.parallel_config.data_parallel_size = 1
    core = Mock(spec=SyncMPClient)
    core.engine_ranks_managed = [0]
    llm.llm_engine.engine_core = core
    caller = UMBPRetentionCaller(llm)
    for prompt, n in (("prompt", 2), (["first", "second"], 1)):
        with pytest.raises(ValueError, match="one prompt and one sample"):
            caller.generate(prompt, SamplingParams(n=n, max_tokens=32), "i", 1, 1000)
    llm.generate.assert_not_called()
    caller.retry_replace("i", 1)
    core.call_utility.assert_called_once_with(
        "umbp_retention_control", "retry_replace", "i", 1
    )


def test_uncertain_replace_replay_bounds(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp import retention

    now = 100.0
    monkeypatch.setattr(retention, "time", SimpleNamespace(monotonic=lambda: now))
    instances = retention.RetentionInstances()
    addresses = [("owner", "adapter", str(i), 1) for i in range(33)]
    keys = ["original-decode"]
    for context in addresses:
        instances.remember(context, keys, 60_000, now)
    keys.clear()
    assert not instances.has_retry(addresses[0])
    assert instances.take_retry(addresses[0]) is None
    instances.remember(addresses[1], ["other-decode"], 20_000, now)
    assert instances.take_retry(addresses[1]) == (("original-decode",), 60_000)
    assert instances.take_retry(addresses[1]) is None
    short = ("owner", "adapter", "short", 2)
    instances.remember(short, [], 1000, now)
    now += 1
    assert not instances.has_retry(short)
    assert instances.take_retry(short) is None
    now += 29
    assert instances.take_retry(addresses[-1]) is None
