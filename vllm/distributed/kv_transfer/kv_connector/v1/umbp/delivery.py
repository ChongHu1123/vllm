# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deliver the initiating request's terminal output when its owner replies."""

import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from functools import partial
from threading import Condition, Event, RLock
from typing import Any

from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason

from .runtime.standalone import _DaemonTransferPool, _StandaloneSchedulerHandle

Send = Callable[[tuple[int, EngineCoreOutputs]], None]
Context = tuple[str, str, str, int]


@dataclass
class _EndFence:
    revision: int
    max_lease_s: float
    future: Future | None = None
    deadline: float | None = None
    waiting_for_native: bool = False


class RetentionDelivery:
    def __init__(self) -> None:
        # All owner operations, including End and explicit replay, enter in
        # EngineCore order. The native handle bounds each network wait.
        self._executor: _DaemonTransferPool | None = None
        self._lock = Condition(RLock())
        self._awaiting: dict[
            str, tuple[Future, Send, tuple[int, EngineCoreOutputs]]
        ] = {}
        self._replacing: dict[Context, int] = {}
        self._cancelled: dict[str, Event] = {}
        self._ends: dict[tuple[str, ...], _EndFence] = {}
        self._active: set[Future] = set()
        self._closed = False
        self._wake: Callable[[], None] | None = None

    def submit(self, fn: Callable, *args: Any) -> Future | None:
        with self._lock:
            if self._closed or len(self._active) >= 32:
                return None
            if self._executor is None:
                self._executor = _DaemonTransferPool(1, "umbp-receipt")
            work = self._executor.submit(fn, *args)
            self._active.add(work)
            work.add_done_callback(self._completed)
            return work

    def _completed(self, work: Future) -> None:
        with self._lock:
            self._active.discard(work)
            self._lock.notify_all()

    def replace(
        self,
        request_id: str,
        context: Context,
        fn: Callable,
        *args: Any,
    ) -> Future | None:
        branch = context[:3]
        cancelled = Event()

        def run():
            try:
                if cancelled.is_set():
                    return {"status": "UNAVAILABLE"}
                return fn(*args)
            finally:
                with self._lock:
                    if self._cancelled.get(request_id) is cancelled:
                        del self._cancelled[request_id]
                    if context in self._replacing:
                        self._replacing[context] -= 1
                        if not self._replacing[context]:
                            del self._replacing[context]

        with self._lock:
            self._expire_ends()
            if branch in self._ends:
                return None
            future = self.submit(run)
            if future is not None:
                self._cancelled[request_id] = cancelled
                self._replacing[context] = self._replacing.get(context, 0) + 1
            return future

    def replacing(self, context: Context) -> bool:
        with self._lock:
            return context in self._replacing

    def end(
        self,
        context: Context,
        runtime: _StandaloneSchedulerHandle,
        fn: Callable,
        *args: Any,
    ) -> dict[str, str] | Future:
        branch, revision = context[:3], context[3]

        def start_window() -> None:
            with self._lock:
                if self._ends.get(branch) is fence and fence.deadline is None:
                    fence.deadline = time.monotonic() + fence.max_lease_s

        def run():
            result = fn(*args)
            with self._lock:
                if result["status"] == "UNAVAILABLE":
                    fence.future = None
                    if not fence.waiting_for_native:
                        fence.waiting_for_native = True
                        # A timed-out Replace can still apply on the native
                        # lane. Start the one confirmation window when it exits.
                        runtime.after_pending_retention(start_window)
                else:
                    self._ends.pop(branch, None)
            return result

        with self._lock:
            self._expire_ends()
            fence = self._ends.get(branch) or _EndFence(
                revision, runtime.max_retention_lease_ms / 1000
            )
            if fence.revision != revision:
                return {"status": "CONFLICT"}
            if fence.future is not None:
                return {"status": "BUSY"}
            if branch not in self._ends and len(self._ends) >= 32:
                return {"status": "BUSY"}
            work = self.submit(run)
            if work is None:
                return {"status": "BUSY"}
            fence.future = work
            self._ends[branch] = fence
            return work

    def _expire_ends(self) -> None:
        if not self._ends:
            return
        now = time.monotonic()
        for branch, fence in tuple(self._ends.items()):
            if (
                fence.future is None
                and fence.deadline is not None
                and fence.deadline <= now
            ):
                del self._ends[branch]

    def fenced(self, context: Context) -> bool:
        with self._lock:
            self._expire_ends()
            return context[:3] in self._ends

    def abort(self, request_ids: list[str]) -> None:
        with self._lock:
            for request_id in request_ids:
                self._awaiting.pop(request_id, None)
                if cancel := self._cancelled.get(request_id):
                    cancel.set()
            self._notify_outputs()

    def wait_for_outputs(self, wake: Callable[[], None] | None = None) -> bool:
        with self._lock:
            if not self._awaiting:
                return False
            if wake is not None:
                self._wake = wake
            return True

    def _notify_outputs(self) -> None:
        if not self._awaiting and self._wake is not None:
            self._wake()
            self._wake = None
        self._lock.notify_all()

    def abort_outputs(self) -> None:
        with self._lock:
            for receipt, send, item in self._awaiting.values():
                out = item[1].outputs[0]
                if receipt.done() and not receipt.cancelled():
                    self._set_receipt(out, receipt)
                else:
                    item[1].outputs = [
                        EngineCoreOutput(
                            out.request_id,
                            [],
                            finish_reason=FinishReason.ABORT,
                            aux_objects=(out.kv_transfer_params or {}).get(
                                "_umbp_abort_aux_objects"
                            ),
                        )
                    ]
                    item[1].packed_logprobs = None
                    item[1].finished_requests = {out.request_id}
                send(item)
            self._awaiting.clear()
            for cancel in self._cancelled.values():
                cancel.set()
            self._notify_outputs()

    def close(self, timeout: float = 0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if timeout:
                self._lock.wait_for(
                    lambda: not self._awaiting and not self._active, timeout
                )
            self.abort_outputs()
            self._cancelled.clear()
            self._replacing.clear()
            self._ends.clear()
            drained = not self._active
        if self._executor is not None:
            self._executor.shutdown(wait=drained, cancel_futures=True)

    def send(self, enqueue: Send, item: tuple[int, EngineCoreOutputs]) -> None:
        client, batch = item
        if self._executor is None or not any(
            out.kv_transfer_params
            and isinstance(out.kv_transfer_params.get("umbp_retention"), Future)
            for out in batch.outputs
        ):
            enqueue(item)
            return

        # Leave the stats, iteration details and unrelated finished ids on the
        # original batch. Copy out only the individual delayed rows.
        ready: list[EngineCoreOutput] = []
        ready_rows = []
        delayed = []
        packed = batch.packed_logprobs
        for index, out in enumerate(batch.outputs):
            params = out.kv_transfer_params
            receipt = params.get("umbp_retention") if params else None
            count = len(packed.slice_request(index).logprobs) if packed else 0
            if not isinstance(receipt, Future):
                if count:
                    ready_rows.append((len(ready), index, count))
                ready.append(out)
                continue
            finished = None
            if batch.finished_requests and out.request_id in batch.finished_requests:
                batch.finished_requests.remove(out.request_id)
                finished = {out.request_id}
            terminal = EngineCoreOutputs(
                engine_index=batch.engine_index,
                outputs=[out],
                timestamp=batch.timestamp,
                finished_requests=finished,
                weight_version=batch.weight_version,
                packed_logprobs=(
                    packed.gather_requests([(0, index, count)], 1)
                    if packed and count
                    else None
                ),
            )
            delayed.append((receipt, terminal))
        batch.outputs = ready
        batch.packed_logprobs = (
            packed.gather_requests(ready_rows, len(ready))
            if packed and ready_rows
            else None
        )
        if ready or batch.finished_requests or batch.scheduler_stats is not None:
            enqueue(item)
        for receipt, terminal in delayed:
            request_id = terminal.outputs[0].request_id
            with self._lock:
                if self._closed:
                    continue
                self._awaiting[request_id] = (receipt, enqueue, (client, terminal))
            receipt.add_done_callback(partial(self._finish, enqueue, client, terminal))

    def _finish(
        self, enqueue: Send, client: int, terminal: EngineCoreOutputs, receipt: Future
    ) -> None:
        out = terminal.outputs[0]
        with self._lock:
            entry = self._awaiting.get(out.request_id)
            if entry is None or entry[0] is not receipt:
                return
            del self._awaiting[out.request_id]
            self._set_receipt(out, receipt)
            enqueue((client, terminal))
            self._notify_outputs()

    @staticmethod
    def _set_receipt(out, receipt: Future) -> None:
        assert out.kv_transfer_params is not None
        out.kv_transfer_params.pop("_umbp_abort_aux_objects", None)
        try:
            out.kv_transfer_params["umbp_retention"] = receipt.result()
        except Exception:
            out.kv_transfer_params["umbp_retention"] = {"status": "UNAVAILABLE"}
