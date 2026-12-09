# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Branch identities for the shared UMBP storage owner."""

import hmac
from uuid import uuid4


class RetentionInstances:
    def __init__(self) -> None:
        self._secret = uuid4().bytes
        self._adapter_epoch = uuid4().hex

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
