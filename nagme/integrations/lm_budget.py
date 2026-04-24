"""Budget tracking + per-fitness timeout for cost-disciplined experiments.

Two utilities:
  * `total_dspy_calls(lm)` — read dspy.LM's history length (call counter).
  * `with_timeout(fn, seconds)` — run a callable in a thread, raise TimeoutError
    if it exceeds the deadline. Used to bound per-fitness-eval wall time so
    one stuck dspy.RLM invocation can't sink an entire experiment.

Why this exists: the Coding Plan budget is finite (90K calls / month at the
time of writing). One ScaffoldGenome with max_llm_calls=100 × 50 problems can
burn 5K calls in a single fitness evaluation. The genome bounds were
tightened (max_llm_calls ≤ 25) but per-evaluation timeouts and a global
budget abort are the second line of defense.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def total_dspy_calls(lm: Any) -> int:
    """Number of LLM calls this dspy.LM has made (length of its .history)."""
    return len(getattr(lm, "history", []) or [])


def total_dspy_calls_across(*lms: Any) -> int:
    """Sum across multiple dspy.LM instances (e.g., main + sub_lm in RLM)."""
    return sum(total_dspy_calls(lm) for lm in lms)


class BudgetExhausted(RuntimeError):
    """Raised when total LM calls exceed the configured budget."""


def assert_budget(used: int, budget: int) -> None:
    if used >= budget:
        raise BudgetExhausted(f"used {used} calls >= budget {budget}")


def with_timeout(fn: Callable[..., T], seconds: float, *args: Any, **kwargs: Any) -> T:
    """Run `fn(*args, **kwargs)` in a thread; raise TimeoutError if it exceeds `seconds`.

    NOTE: the underlying call is NOT killed — Python threads cannot be force-
    terminated. The thread continues in the background; we just stop waiting
    on it. For LM calls this means the call eventually completes and bills
    against the budget anyway. The benefit is the experiment loop unblocks
    and stops feeding more requests.
    """
    result: list[T | None] = [None]
    error: list[BaseException | None] = [None]

    def _runner() -> None:
        try:
            result[0] = fn(*args, **kwargs)
        except BaseException as exc:
            error[0] = exc

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join(timeout=seconds)
    if t.is_alive():
        raise TimeoutError(
            f"{fn.__name__ if hasattr(fn, '__name__') else 'callable'} exceeded {seconds}s"
        )
    if error[0] is not None:
        raise error[0]
    return result[0]  # type: ignore[return-value]
