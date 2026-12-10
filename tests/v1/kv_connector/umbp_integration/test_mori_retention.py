# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the scheduler adapter against a real standalone MoRI owner."""

import os
import queue
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import Future
from contextlib import closing
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from tests.v1.kv_connector.umbp_test_utils import standalone_server
from tests.v1.kv_connector.unit.utils import make_kv_cache_group
from vllm import SamplingParams
from vllm.config import CacheConfig, DeviceConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector import (
    UMBPStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockIdentityCodec,
    KVLayoutDescriptor,
    RankTopology,
    UMBPNamespace,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.retention import (
    RetentionInstances,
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
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequestType,
    FinishReason,
)
from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus


def receipt(value):
    return value.result(timeout=10) if isinstance(value, Future) else value


@pytest.mark.parametrize("failure", ["thread_start", "submit"])
def test_open_recovers_capacity_after_local_failure(monkeypatch, failure):
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.delivery import (
        RetentionDelivery,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone import (
        _DaemonTransferPool,
    )

    entered, release = Event(), Event()

    def owner_epoch():
        entered.set()
        assert release.wait(10)
        return "e" * 32

    runtime = Mock(spec=_StandaloneSchedulerHandle)
    runtime.retention_owner_epoch.side_effect = owner_epoch
    runtime.max_retention_lease_ms = 60000
    runtime.end_context.return_value = "APPLIED"
    scheduler = object.__new__(UMBPStoreConnectorScheduler)
    scheduler.runtime = runtime
    scheduler.retention_delivery = dispatch = RetentionDelivery()
    scheduler._retention_instances = RetentionInstances()
    connector = object.__new__(UMBPStoreConnector)
    connector.connector_scheduler = scheduler
    core = object.__new__(EngineCoreProc)
    core.scheduler = SimpleNamespace(get_kv_connector=lambda: connector)
    core.shutdown_state = EngineShutdownState.RUNNING
    core.output_queue = queue.Queue()

    def submit(call_id, *args):
        core._handle_client_request(
            EngineCoreRequestType.UTILITY,
            (3, call_id, "umbp_retention_control", args),
        )

    def read(call_id):
        client, batch = core.output_queue.get(timeout=5)
        reply = batch.utility_output
        assert client == 3 and reply.call_id == call_id
        return reply

    try:
        with monkeypatch.context() as fault:
            target, method = (
                (Thread, "start")
                if failure == "thread_start"
                else (_DaemonTransferPool, "submit")
            )
            fault.setattr(target, method, Mock(side_effect=RuntimeError(failure)))
            for call_id in range(100, 132):
                submit(call_id, "open")
                reply = read(call_id)
                assert failure in reply.failure_message and reply.result is None
            runtime.retention_owner_epoch.assert_not_called()

        # Reuse all 32 slots on the same EngineCore while its first RPC waits.
        for call_id in range(1, 33):
            submit(call_id, "open")
        assert entered.wait(5)
        submit(33, "open")
        assert read(33).result.result == {"status": "BUSY"}
        release.set()
        for call_id in range(1, 33):
            opened = read(call_id).result.result
            assert opened["status"] == "APPLIED"
        assert runtime.retention_owner_epoch.call_count == 32
        submit(34, "end", opened["instance"], 1)
        assert read(34).result.result == {"status": "APPLIED"}
        runtime.end_context.assert_called_once()
    finally:
        release.set()
        dispatch.close()


def test_uncertain_end_fences_replay_and_expires(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp import (
        delivery as delivery_module,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.delivery import (
        RetentionDelivery,
    )

    now = 100.0
    monkeypatch.setattr(delivery_module, "time", SimpleNamespace(monotonic=lambda: now))
    entered, release = Event(), Event()
    caps = SimpleNamespace(version=1, owner_epoch="e" * 32, max_lease_ms=60000)

    def block(*args):
        entered.set()
        assert release.wait(10)
        return SimpleNamespace(name="APPLIED")

    owner = SimpleNamespace(
        get_lifetime_capabilities=lambda: caps,
        replace_context=block,
        end_context=Mock(return_value=SimpleNamespace(name="UNAVAILABLE")),
    )
    monkeypatch.setitem(
        sys.modules, "mori.umbp", SimpleNamespace(ContextRevision=lambda *args: args)
    )
    runtime = _StandaloneSchedulerHandle(owner, "test", 0.1, 1)
    scheduler = object.__new__(UMBPStoreConnectorScheduler)
    scheduler.runtime = runtime
    scheduler.retention_delivery = dispatch = RetentionDelivery()
    scheduler._retention_instances = instances = RetentionInstances()

    def control(*args):
        return receipt(scheduler.retention_control(*args))

    try:
        opened = control("open")["instance"]
        context = instances.revision(opened, 1)
        assert context is not None
        first = dispatch.replace(
            "first",
            context,
            scheduler._replace_snapshot,
            runtime,
            instances,
            context,
            ["k"],
            30000,
        )
        assert entered.wait(5)
        assert receipt(first) == {"status": "UNAVAILABLE", "key_count": 1}
        # The native lane locally rejects these calls. They must not evict
        # the replay material for the original, possibly committed snapshot.
        for index in range(32):
            other = instances.open(caps.owner_epoch)
            revision = instances.revision(other, 1)
            assert revision is not None
            rejected = dispatch.replace(
                f"blocked-{index}",
                revision,
                scheduler._replace_snapshot,
                runtime,
                instances,
                revision,
                ["other"],
                30000,
            )
            assert receipt(rejected) == {"status": "BUSY", "key_count": 1}
            assert control("retry_replace", other, 1) == {
                "status": "NO_PENDING_REPLACE"
            }
        assert instances.has_retry(context)
        assert control("end", opened, 2) == {"status": "UNAVAILABLE"}
        owner.end_context.assert_not_called()
        assert control("retry_replace", opened, 1) == {"status": "BUSY"}
        assert dispatch.replace("late", (*context[:3], 3), pytest.fail) is None
        now = 200.0
        physical = next(iter(runtime._control._active))
        completed = Event()
        physical.add_done_callback(lambda _: completed.set())
        release.set()
        assert completed.wait(5)
        # No poll or retry at t=200. The window is anchored by completion,
        # and an uncertain retry at t=259 must not move it.
        now = 259.0
        assert control("end", opened, 2) == {"status": "UNAVAILABLE"}
        assert control("end", opened, 3) == {"status": "CONFLICT"}
        for _ in range(31):
            assert control("end", instances.open(caps.owner_epoch), 1) == {
                "status": "UNAVAILABLE"
            }
        new = instances.open(caps.owner_epoch)
        assert control("end", new, 1) == {"status": "BUSY"}
        other_entered, other_release = Event(), Event()

        def other_open():
            other_entered.set()
            assert other_release.wait(10)
            return caps

        owner.get_lifetime_capabilities = other_open
        unrelated = scheduler.retention_control("open")
        other_completed = Event()
        try:
            assert other_entered.wait(5)
            runtime.after_pending_retention(other_completed.set)
            now = 260.0
            assert not dispatch.fenced(context)
        finally:
            other_release.set()
        receipt(unrelated)
        assert other_completed.wait(5)
        owner.end_context.return_value.name = "APPLIED"
        assert control("end", new, 1) == {"status": "APPLIED"}
        assert control("end", opened, 2) == {"status": "APPLIED"}
    finally:
        release.set()
        dispatch.close()
        runtime.close()


def test_retention_capacity_abort_and_close():
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.delivery import (
        RetentionDelivery,
    )

    dispatch = RetentionDelivery()
    instances = RetentionInstances()
    runtime = Mock(spec=_StandaloneSchedulerHandle)
    runtime.retention_busy = False
    runtime.max_retention_lease_ms = 60000
    scheduler = object.__new__(UMBPStoreConnectorScheduler)
    scheduler._retention_instances, scheduler.runtime, scheduler.retention_delivery = (
        instances,
        runtime,
        dispatch,
    )
    address = instances.open("e" * 32)
    context = instances.revision(address, 1)
    assert context is not None
    entered, release = Event(), Event()

    def slow():
        entered.set()
        assert release.wait(10)
        return {"status": "APPLIED", "key_count": 0}

    sent: queue.Queue[tuple[int, EngineCoreOutputs]] = queue.Queue()
    try:
        for i in range(32):
            req_id = str(i)
            work = dispatch.replace(
                req_id, (*context[:3], i + 1), slow if i == 0 else pytest.fail
            )
            assert work is not None
            if i == 0:
                assert entered.wait(5)
            out = EngineCoreOutput(
                request_id=req_id,
                new_token_ids=[],
                finish_reason=FinishReason.LENGTH,
                kv_transfer_params={"umbp_retention": work},
            )
            dispatch.send(
                sent.put_nowait,
                (0, EngineCoreOutputs(outputs=[out], finished_requests={req_id})),
            )
        assert dispatch.replace("extra", (*context[:3], 33), pytest.fail) is None
        assert scheduler.retention_control("retry_replace", address, 1) == {
            "status": "BUSY"
        }
        assert scheduler.retention_control("retry_replace", address, 33) == {
            "status": "NO_PENDING_REPLACE"
        }
        assert scheduler.retention_control("retry_replace", "invalid", 1) == {
            "status": "INVALID"
        }
        assert scheduler.retention_control("end", address, 40) == {"status": "BUSY"}
        dispatch.abort([str(i) for i in range(1, 32)])
        dispatch.close()
        _, aborted = sent.get_nowait()
        assert aborted.finished_requests == {"0"}
        assert aborted.outputs[0].finish_reason == FinishReason.ABORT
        assert aborted.outputs[0].kv_transfer_params is None
        assert sent.empty()
    finally:
        release.set()
        dispatch.close()


@pytest.mark.parametrize("mode", ["wait", "abort"])
def test_pause_preserves_deferred_output(mode):
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.delivery import (
        RetentionDelivery,
    )

    core = object.__new__(EngineCoreProc)
    core.scheduler = Mock()
    core.scheduler.finish_requests.return_value = []
    core.vllm_config = SimpleNamespace(aux_output_config=SimpleNamespace(enabled=True))
    core.has_work = lambda: False
    core._finish_pause = Mock()
    core._idle_state_callbacks = []
    core.input_queue = queue.Queue()
    core.output_queue = queue.Queue()
    core._retention_delivery = dispatch = RetentionDelivery()
    release = Event()

    def slow():
        assert release.wait(10)
        return {"status": "APPLIED"}

    try:
        first = dispatch.replace("r", ("o", "a", "b", 1), slow)
        assert first is not None
        row = EngineCoreOutput(
            request_id="r",
            new_token_ids=[7],
            finish_reason=FinishReason.LENGTH,
            kv_transfer_params={"umbp_retention": first},
        )
        dispatch.send(
            core.output_queue.put_nowait, (0, EngineCoreOutputs(outputs=[row]))
        )
        paused = core.pause_scheduler(mode, clear_cache=False)
        if mode == "wait":
            assert paused is not None and not paused.done()
            core._notify_idle_state_callbacks()
            core._finish_pause.assert_not_called()
            release.set()
            assert core.input_queue.get(timeout=5) == (
                EngineCoreRequestType.WAKEUP,
                None,
            )
            core._notify_idle_state_callbacks()
            assert paused.result(timeout=0) is None
        else:
            assert paused is None
        _, output = core.output_queue.get_nowait()
        assert output.outputs[0].finish_reason == (
            FinishReason.LENGTH if mode == "wait" else FinishReason.ABORT
        )
        assert output.outputs[0].new_token_ids == ([7] if mode == "wait" else [])
        assert output.outputs[0].aux_objects is None
        core._finish_pause.assert_called_once()
        release.set()
        first.result(timeout=5)
        assert core.output_queue.empty()
    finally:
        release.set()
        dispatch.close()


@pytest.mark.parametrize("now,remaining", [(109.0, 1.0), (111.0, 0.0)])
def test_shutdown_drain_uses_remaining_time(monkeypatch, now, remaining):
    from vllm.v1.engine import core as core_module

    monkeypatch.setattr(core_module, "time", SimpleNamespace(monotonic=lambda: now))
    core = object.__new__(EngineCoreProc)
    core._shutdown_started_at = 100.0
    core.shutdown_state = EngineShutdownState.REQUESTED
    core.has_work = lambda: False
    core.scheduler = Mock()
    core.scheduler.get_num_unfinished_requests.return_value = 0
    core.vllm_config = SimpleNamespace(shutdown_timeout=10)
    core._retention_delivery = Mock()
    assert not core._handle_shutdown()
    core._retention_delivery.close.assert_called_once_with(remaining)


def _retention_engine(scheduler, owner, monkeypatch):
    scheduler.finished_req_ids_dict = defaultdict(set)
    config = scheduler.vllm_config
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="UMBPStoreConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={
            "mode": "standalone",
            "endpoint": "/test.sock",
            "key_namespace": "receipt-test",
            "load_async": False,
        },
    )
    monkeypatch.setitem(
        sys.modules, "mori.umbp", SimpleNamespace(ContextRevision=lambda *args: args)
    )
    handle = _StandaloneSchedulerHandle(owner, "test", 15, 1)
    monkeypatch.setattr(
        StandaloneRuntime, "create_scheduler_handle", lambda *args: handle
    )
    connector = UMBPStoreConnector(
        config, KVConnectorRole.SCHEDULER, scheduler.kv_cache_config
    )
    scheduler.connector = connector
    core = object.__new__(EngineCoreProc)
    core.scheduler = scheduler
    core.output_queue = queue.Queue()
    core._retention_delivery = getattr(connector, "retention_delivery", None)
    core.post_step = lambda model_executed: None
    return core


@pytest.mark.parametrize("lost_reply", [False, True, "queued"])
def test_first_replace_does_not_block_engine_step(tmp_path, monkeypatch, lost_reply):
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp import (
        retention as retention_module,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp import (
        scheduler as connector_module,
    )

    queued = lost_reply == "queued"
    now = 100.0
    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(retention_module, "time", clock)
    monkeypatch.setattr(connector_module, "time", clock)
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path),
        enable_prefix_caching=True,
        skip_tokenizer_init=True,
        max_num_batched_tokens=64,
        max_model_len=64,
    )
    entered, release = Event(), Event()
    open_entered, open_release = Event(), Event()
    calls = []

    def replace(context, keys, lease):
        calls.append(("replace", context, tuple(keys), lease))
        entered.set()
        if not release.wait(10):
            raise AssertionError("scheduler waited for the first owner reply")
        if lost_reply and len(calls) == 1:
            raise TimeoutError("reply lost after commit")
        return SimpleNamespace(name="DUPLICATE" if lost_reply else "APPLIED")

    def end(context):
        calls.append(("end", context))
        return SimpleNamespace(name="APPLIED")

    owner = SimpleNamespace(
        get_lifetime_capabilities=lambda: SimpleNamespace(
            version=1, owner_epoch="e" * 32, max_lease_ms=60000
        ),
        batch_exists=lambda keys: [False] * len(keys),
        replace_context=replace,
        end_context=end,
    )
    core = _retention_engine(scheduler, owner, monkeypatch)

    def step():
        scheduled = scheduler.schedule()
        ids = list(scheduled.num_scheduled_tokens)
        tokens = np.arange(len(ids), dtype=np.int32).reshape(-1, 1) + 7
        probs = LogprobsLists(tokens, tokens.astype(np.float32), tokens[:, 0], None)
        model = ModelRunnerOutput(
            req_ids=ids, sampled_token_ids=tokens.tolist(), logprobs=probs
        )
        return scheduler.update_from_output(scheduled, model), True

    core.step_fn = step
    params = SamplingParams(max_tokens=1, logprobs=1)
    retained, plain, next_req = create_requests(
        num_requests=3,
        num_tokens=17,
        req_ids=["retained", "plain", "next"],
        sampling_params=params,
    )
    try:
        address = receipt(core.umbp_retention_control("open"))["instance"]
        if queued:
            original_caps = owner.get_lifetime_capabilities

            def block_open():
                open_entered.set()
                assert open_release.wait(10)
                return original_caps()

            owner.get_lifetime_capabilities = block_open
            other = core.umbp_retention_control("open")
            assert open_entered.wait(5)
        retained.kv_transfer_params = {
            "umbp_retention": {"instance": address, "revision": 1, "lease_ms": 30000}
        }
        scheduler.add_request(retained)
        scheduler.add_request(plain)
        core._process_engine_step()
        if queued:
            # The first Replace waited longer than its whole replay budget
            # behind another instance, before its own RPC began.
            now += 60.0
            open_release.set()
            assert receipt(other)["status"] == "APPLIED"
        assert entered.wait(5)
        _, batch = core.output_queue.get(timeout=2)
        assert [o.request_id for o in batch.outputs] == ["plain"]
        assert batch.finished_requests == {"plain"}
        assert batch.outputs[0].new_token_ids == [8]
        assert batch.packed_logprobs.slice_request(0).logprob_token_ids.tolist() == [
            [8]
        ]
        # The scheduler can run a later request while End and the first receipt wait.
        early_end = None
        if not lost_reply:
            early_end = core.umbp_retention_control("end", address, 2)
            assert isinstance(early_end, Future) and not early_end.done()
        scheduler.add_request(next_req)
        core._process_engine_step()
        _, next_batch = core.output_queue.get(timeout=2)
        assert [o.request_id for o in next_batch.outputs] == ["next"]
        assert [c[0] for c in calls] == ["replace"]
        release.set()
        _, final = core.output_queue.get(timeout=5)
        assert [o.request_id for o in final.outputs] == ["retained"]
        assert final.finished_requests == {"retained"}
        assert final.outputs[0].new_token_ids == [7]
        assert final.packed_logprobs.slice_request(0).logprob_token_ids.tolist() == [
            [7]
        ]
        assert final.outputs[0].kv_transfer_params == {
            "umbp_retention": {
                "status": "UNAVAILABLE" if lost_reply else "APPLIED",
                "key_count": 1,
            }
        }
        if lost_reply:
            assert receipt(
                core.umbp_retention_control("retry_replace", address, 1)
            ) == {"status": "DUPLICATE"}
            assert calls[0] == calls[1]
            early_end = core.umbp_retention_control("end", address, 2)
        assert receipt(early_end) == {"status": "APPLIED"}
        assert calls[-1] == ("end", (*calls[0][1][:3], 2))
        assert core.output_queue.empty()
    finally:
        open_release.set()
        release.set()
        scheduler.shutdown()


@pytest.mark.parametrize(
    "mode,prompt,prompt_start,steps,prefill,expected",
    [
        ("abort", 4, 3, 1, "cold", []),
        ("abort", 15, 0, 2, "cold", [(0, 15)]),
        ("abort", 14, 0, 4, "cold", [(0, 16)]),
        ("abort", 17, 0, 3, "cold", [(0, 16), (16, 18)]),
        ("abort", 40, 19, 1, "chunked", [(16, 32)]),
        ("abort", 40, 3, 1, "hit", [(0, 16), (16, 32)]),
        ("success", 4, 3, 1, "cold", [(0, 4)]),
        ("success", 15, 0, 2, "cold", [(0, 16)]),
        ("cancel", 17, 0, 3, "cold", []),
    ],
    ids=[
        "first",
        "full-to-tail",
        "drop-tail",
        "shorten-tail",
        "chunked",
        "hit",
        "success",
        "success-full",
        "cancel",
    ],
)
def test_deferred_terminal_aux_objects(
    tmp_path, monkeypatch, mode, prompt, prompt_start, steps, prefill, expected
):
    from tests.v1.core.test_aux_objects import (
        _abort,
        _add,
        _Engine,
        _engine_core,
        _model_output,
        _spans,
        _turn,
    )
    from vllm.config import AuxOutputConfig
    from vllm.distributed.aux_output_connector.object_store import (
        AuxSampleReleaser,
        read_aux_rows,
    )
    from vllm.v1.engine import CheckpointState

    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    config = dict(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_num_batched_tokens=16 if prefill == "chunked" else 64,
        max_model_len=64,
    )

    def make_aux_engine():
        engine = _Engine(**config)
        if prefill == "hit":
            _turn(engine, "warm", prompt)
            engine.pause()
        return engine

    chunks = 2 if prefill == "chunked" else 0
    if mode == "abort":
        # The native abort at the same client-visible point provides the
        # reference even when the terminal step has already been scheduled.
        native = make_aux_engine()
        _add(native, "r", prompt, steps, prompt_start=prompt_start)
        for _ in range(chunks):
            chunk = native.schedule()
            assert chunk.num_scheduled_tokens == {"r": 16}
            assert not native.step(chunk)
        for _ in range(steps - 1):
            native.step(native.schedule(), {"r": [7]})
        pending = native.schedule()
        original_abort = _abort(native, "r")
        native.step(pending, {"r": [7]})
        native.close()
        assert _spans(original_abort.aux_objects or []) == expected

    aux = make_aux_engine()
    scheduler = aux.scheduler
    scheduler.vllm_config.aux_output_config = AuxOutputConfig(
        enable_return_routed_experts=True, object_key_prefix="job"
    )
    entered, release = Event(), Event()

    def replace(*args):
        entered.set()
        assert release.wait(10)
        return SimpleNamespace(name="APPLIED")

    owner = SimpleNamespace(
        get_lifetime_capabilities=lambda: SimpleNamespace(
            version=1, owner_epoch="e" * 32, max_lease_ms=60000
        ),
        batch_exists=lambda keys: [False] * len(keys),
        replace_context=replace,
        end_context=lambda *args: SimpleNamespace(name="APPLIED"),
    )
    core = _retention_engine(scheduler, owner, monkeypatch)
    core.vllm_config = scheduler.vllm_config
    core._checkpoint_state = CheckpointState.RUNNING
    core.collective_rpc = _engine_core(aux).collective_rpc
    core.model_executor = Mock()
    core.engines_running = False
    core.batch_queue = None

    def step():
        schedule = scheduler.schedule()
        sampled = {"r": [7]} if "r" in aux.complete(schedule) else {}
        model = _model_output(schedule, sampled)
        if sampled:
            model.logprobs = LogprobsLists(
                np.array([[7]], dtype=np.int32),
                np.array([[0]], dtype=np.float32),
                np.array([1], dtype=np.int32),
            )
        return scheduler.update_from_output(schedule, model), bool(model.req_ids)

    core.step_fn = step
    try:
        address = receipt(core.umbp_retention_control("open"))["instance"]
        req = _add(aux, "r", prompt, steps, prompt_start=prompt_start)
        assert req.sampling_params is not None
        req.sampling_params.logprobs = 1
        req.kv_transfer_params = {
            "umbp_retention": {"instance": address, "revision": 1, "lease_ms": 30000}
        }
        for chunk_index in range(chunks):
            core._process_engine_step()
            assert req.num_computed_tokens == 16 * (chunk_index + 1)
            assert req.num_output_tokens == 0
            while not core.output_queue.empty():
                _, batch = core.output_queue.get_nowait()
                assert not batch.outputs and not batch.finished_requests
        for _ in range(steps - 1):
            core._process_engine_step()
            _, batch = core.output_queue.get(timeout=5)
            assert batch.outputs[0].new_token_ids == [7]
            assert batch.outputs[0].aux_objects is None
            assert batch.packed_logprobs.slice_request(
                0
            ).logprob_token_ids.tolist() == [[7]]
        core._process_engine_step()
        assert entered.wait(5)
        if prefill == "hit":
            assert aux.hits["r"] == 32
        # Drain the scheduler's finished-id / worker metadata step; the
        # retained terminal is still waiting for its owner.
        while core.has_work():
            core._process_engine_step()
        while not core.output_queue.empty():
            _, housekeeping = core.output_queue.get_nowait()
            assert not housekeeping.outputs and not housekeeping.finished_requests
        if mode == "abort":
            assert core.pause_scheduler("abort", clear_cache=False) is None
        elif mode == "cancel":
            core.abort_requests(["r"])
        release.set()
        assert receipt(core.umbp_retention_control("end", address, 2)) == {
            "status": "APPLIED"
        }
        if mode == "cancel":
            listing = None
        else:
            _, batch = core.output_queue.get(timeout=5)
            (out,) = batch.outputs
            assert out.request_id == "r" and batch.finished_requests == {"r"}
            if mode == "abort":
                assert out.finish_reason == FinishReason.ABORT
                assert out.new_token_ids == [] and batch.packed_logprobs is None
                assert out.kv_transfer_params is None
                if not expected:
                    assert out.aux_objects is None
            else:
                assert out.finish_reason == FinishReason.LENGTH
                assert out.new_token_ids == [7]
                assert batch.packed_logprobs.slice_request(
                    0
                ).logprob_token_ids.tolist() == [[7]]
                assert set(out.kv_transfer_params) == {"umbp_retention"}
                assert out.kv_transfer_params["umbp_retention"]["status"] == "APPLIED"
            listing = out.aux_objects
        assert core.output_queue.empty()
        assert _spans(listing or []) == expected
        aux.pause()
        for key, start, end in listing or []:
            rows = read_aux_rows(aux.store, [key], "routed_experts", timeout_s=0)
            assert rows[:, 0, 0].tolist() == list(range(start, end))
        before = set(aux.client.objects)
        assert before
        releaser = AuxSampleReleaser(
            aux.store, "job", "g/1", num_samples=2, num_shared_tokens=0
        )
        releaser.add("r", listing)
        releaser.release("r")
        assert set(aux.client.objects) == before - {key for key, _, _ in listing or []}
        releaser.release("other")
        assert aux.client.objects == {}
    finally:
        release.set()
        aux.worker.close()
        scheduler.shutdown()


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

            def control(*args):
                return receipt(scheduler.retention_control(*args))

            opened = control("open")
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
                    assert receipt(dp_scheduler.retention_control("open")) == {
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
                return receipt(result["umbp_retention"])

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
                    assert control("retry_replace", instance, 1) == {"status": "BUSY"}
                    assert control("retry_replace", instance, 2) == {
                        "status": "NO_PENDING_REPLACE"
                    }
                    assert len(calls) == 1
                assert control("retry_replace", instance, 1) == {"status": "DUPLICATE"}
                ctx.setattr(type(handle), "retention_busy", True)
                assert control("retry_replace", instance, 1) == {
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
            assert control("end", instance, 3)["status"] == "APPLIED"
            assert control("end", instance, 3)["status"] == "DUPLICATE"
            assert finish(request("late", 4))["status"] == "ENDED"

            reopened = control("open")["instance"]
            assert reopened != instance
            assert finish(request("reopened", 1, reopened))["status"] == "APPLIED"
            assert control("end", instance, 3)["status"] == "DUPLICATE"
            assert (
                finish(request("reopened-retry", 1, reopened))["status"] == "DUPLICATE"
            )

            early_end = control("open")["instance"]
            assert control("end", early_end, 2)["status"] == "APPLIED"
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
            assert receipt(result["umbp_retention"]) == {
                "status": "APPLIED",
                "key_count": 0,
            }
            over = request("over-limit", 3, reopened)
            over.kv_transfer_params["umbp_retention"]["lease_ms"] = 3_600_001
            assert finish(over)["status"] == "LIMIT"
            _, result = scheduler.request_finished(short, ([], []))
            assert result is not None
            assert receipt(result["umbp_retention"])["status"] == "DUPLICATE"
            assert handle.clear()
            assert control("end", reopened, 4)["status"] == "STALE_EPOCH"
            fresh = control("open")["instance"]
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
