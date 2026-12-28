"""Bounded retries for requests that only read from a provider. Never use this for a submission."""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable

import requests

_MAX_FAILURES_IN_A_ROW = 6
_FIRST_BACKOFF_SECONDS = 5
_MAX_BACKOFF_SECONDS = 60


class ReadError(RuntimeError):
    """A read was refused or kept failing. ``status`` is set when the provider refused it."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def read(fetch: Callable[[], Any], what: str, deadline: float, *, not_ready: tuple[int, ...] = ()) -> Any:
    """Call ``fetch`` until it works, retrying only what can pass.

    That is a network error, 408, 429, 5xx, or a status listed in ``not_ready``.
    """
    failures = 0
    while True:
        try:
            return fetch()
        except requests.RequestException as exc:
            status = status_code(exc)
            if status is not None and status < 500 and status not in {408, 429, *not_ready}:
                raise ReadError(f"the {what} request was refused with {describe(exc)}", status) from None
            failures += 1
            problem = f"the {what} request failed {failures} time(s) in a row, last with {describe(exc)}"
            if failures >= _MAX_FAILURES_IN_A_ROW:
                raise ReadError(problem) from None
            wait = _retry_after(exc)
            if wait is None:
                wait = min(_MAX_BACKOFF_SECONDS, _FIRST_BACKOFF_SECONDS * 2 ** (failures - 1))
            if time.monotonic() + wait >= deadline:
                raise ReadError(f"{problem}, and the time limit leaves no room for another try") from None
        time.sleep(wait)


def status_code(exc: Exception) -> int | None:
    # A Response with an error status is falsy, so compare with None.
    response = getattr(exc, "response", None)
    return None if response is None else response.status_code


def describe(exc: Exception) -> str:
    """Name an error without the addresses that requests puts into its messages."""
    status = status_code(exc)
    if status is not None:
        try:
            detail = exc.response.json()["detail"]
        except (ValueError, KeyError, TypeError):
            return f"HTTP {status}"
        if isinstance(detail, list):
            detail = "; ".join(str(item.get("msg")) for item in detail if isinstance(item, dict))
        return f"HTTP {status}: {clean(detail)}"
    if isinstance(exc, requests.RequestException):
        return type(exc).__name__
    return clean(exc) if str(exc) else type(exc).__name__


def clean(value: Any) -> str:
    return re.sub(r"(https?://|data:)\S+", "<address>", str(value))[:500]


def _retry_after(exc: requests.RequestException) -> float | None:
    """Seconds from a Retry-After header, given as a number or an HTTP date."""
    value = None if exc.response is None else exc.response.headers.get("Retry-After")
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except ValueError:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - datetime.now(timezone.utc)).total_seconds()
    return max(1.0, seconds)
