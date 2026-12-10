# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Branch identities for the shared UMBP storage owner."""

import hmac
import time
from threading import Lock
from uuid import uuid4


class RetentionInstances:
    def __init__(self) -> None:
        self._secret = uuid4().bytes
        self._adapter_epoch = uuid4().hex
        self._lock = Lock()
        # Scheduler-local replay material only for unacknowledged RPCs.
        self._pending: dict[
            tuple[str, str, str, int], tuple[float, tuple[str, ...], int]
        ] = {}

    def remember(
        self,
        context: tuple[str, str, str, int],
        keys: list[str],
        lease_ms: int,
        started: float,
    ) -> None:
        now = time.monotonic()
        deadline = started + min(30.0, lease_ms / 1000)
        with self._lock:
            self._pending = {k: v for k, v in self._pending.items() if v[0] > now}
            if deadline <= now or context in self._pending:
                return
            if len(self._pending) >= 32:
                del self._pending[next(iter(self._pending))]
            self._pending[context] = (deadline, tuple(keys), lease_ms)

    def has_retry(self, context: tuple[str, str, str, int]) -> bool:
        with self._lock:
            entry = self._pending.get(context)
            return entry is not None and entry[0] > time.monotonic()

    def take_retry(
        self, context: tuple[str, str, str, int]
    ) -> tuple[tuple[str, ...], int] | None:
        with self._lock:
            entry = self._pending.pop(context, None)
            if entry is None or entry[0] <= time.monotonic():
                return None
            return entry[1], entry[2]

    def forget_through(self, context: tuple[str, str, str, int]) -> None:
        with self._lock:
            for old in tuple(self._pending):
                if old[:3] == context[:3] and old[3] <= context[3]:
                    del self._pending[old]

    def open(self, owner_epoch: str) -> str:
        identity = owner_epoch + uuid4().hex
        signature = hmac.digest(self._secret, identity.encode(), "sha256").hex()
        return identity + signature

    def revision(
        self, instance: object, revision: object
    ) -> tuple[str, str, str, int] | None:
        if (
            not isinstance(instance, str)
            or len(instance) != 128
            or not instance.isascii()
            or type(revision) is not int
            or not 0 < revision < 2**64
        ):
            return None
        identity, signature = instance[:64], instance[64:]
        expected = hmac.digest(self._secret, identity.encode(), "sha256").hex()
        if not hmac.compare_digest(signature, expected):
            return None
        return identity[:32], self._adapter_epoch, identity[32:], revision
