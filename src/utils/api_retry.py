"""Retry helpers for transient cloud API failures (connection errors, timeouts, 5xx)."""
import time
from typing import Callable, Optional, TypeVar

T = TypeVar("T")

_RETRYABLE_PHRASES = (
    "connection error",
    "connection reset",
    "connection refused",
    "connect timeout",
    "timed out",
    "timeout",
    "rate limit",
    "429",
    "503",
    "502",
    "504",
    "temporarily unavailable",
    "server disconnected",
    "econnreset",
    "broken pipe",
)


def is_retryable_api_error(exc: BaseException) -> bool:
    """True for connection/timeouts and other likely-transient API failures."""
    type_name = type(exc).__name__.lower()
    if any(token in type_name for token in ("connection", "timeout", "connect")):
        return True
    msg = str(exc).lower()
    return any(phrase in msg for phrase in _RETRYABLE_PHRASES)


def call_with_api_retries(
    fn: Callable[[], T],
    *,
    max_attempts: int = 5,
    base_delay_seconds: float = 2.0,
    max_delay_seconds: float = 60.0,
    operation: str = "API call",
) -> T:
    """Run fn(); on retryable errors, sleep with exponential backoff and retry."""
    last_exc: Optional[BaseException] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if not is_retryable_api_error(exc) or attempt >= max_attempts:
                raise
            delay = min(base_delay_seconds * (2 ** (attempt - 1)), max_delay_seconds)
            print(
                f"  ⚠ {operation} failed ({exc}); "
                f"retrying in {delay:.0f}s (attempt {attempt}/{max_attempts}) ..."
            )
            time.sleep(delay)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"{operation} failed with no exception")
