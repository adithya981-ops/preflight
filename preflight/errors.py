"""The one exception raised when a dataset cannot be audited."""

from __future__ import annotations


class DatasetRejected(ValueError):
    """The dataset fails the input contract (SPEC 4.3).

    `reason` is a stable machine-readable code; the message is for people.
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
