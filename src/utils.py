"""Small helpers shared across pipeline modules."""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
from typing import ParamSpec, TypeVar, cast

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


def time_execution(func: Callable[P, R]) -> Callable[P, R]:
    """Log how long ``func`` took without changing what it returns.

    The duration is recorded in a ``finally`` block, so a slow failure is
    visible too. ``functools.wraps`` keeps the name, docstring and signature
    available to callers and to introspection.
    """

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        started = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.info("%s took %.2f ms", func.__qualname__, elapsed_ms)

    return cast(Callable[P, R], wrapper)
