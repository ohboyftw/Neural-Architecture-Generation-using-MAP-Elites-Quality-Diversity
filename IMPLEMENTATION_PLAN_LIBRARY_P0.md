# NAGME v0.1 — P0 Evaluator Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Introduce a stateful `Evaluator` protocol plus three production-grade built-in evaluators (`SyntheticFitness`, `CachedFitness`, `SpectralProxyFitness`) so every integration consumes fitness through one contract instead of ad-hoc closures. This is the foundation for v0.1 of the `nagme` library.

**Architecture:** Extend `nagme/core.py` with a runtime-checkable `Evaluator` Protocol, a `FunctionEvaluator` adapter that lifts plain `FitnessFn`s, a module-level `as_fitness_fn()` helper that wraps `evaluate()` with never-raises semantics, and an `EvaluatorContext` context manager for deterministic setup/teardown. Ship evaluators in a new `nagme/evaluators/` package; each file is one evaluator class plus a module-level factory where relevant. Existing integrations (`nasbench201`, `openmythos`) gain a module-level `evaluator()` factory returning the new type; their legacy fitness closures stay intact for back-compat.

**Tech Stack:** Python 3.10+, Pydantic v2, pytest, stdlib `contextlib` + `typing.Protocol`. No new runtime dependencies. PyTorch only required for `SpectralProxyFitness` (lazy imported, gated test).

**Pre-flight:** Confirm baseline is green.

```bash
cd /d/Home/NAGME/Neural-Architecture-Generation-using-MAP-Elites-Quality-Diversity
PYTHONIOENCODING=utf-8 py -m pytest tests/ -q
```

Expected: 170 passed.

---

## File Structure

**Created:**
- `nagme/evaluators/__init__.py` — re-exports the three concrete evaluators.
- `nagme/evaluators/synthetic.py` — `SyntheticFitness`.
- `nagme/evaluators/cached.py` — `CachedFitness` + `from_nb201` classmethod.
- `nagme/evaluators/spectral_proxy.py` — `SpectralProxyFitness`.
- `tests/test_evaluator_protocol.py` — Protocol conformance + helper semantics.
- `tests/test_evaluators_synthetic.py` — Determinism + value range.
- `tests/test_evaluators_cached.py` — Lookup, missing-key, round-trip.
- `tests/test_evaluators_spectral_proxy.py` — Tiny-model end-to-end, OOM fallback.
- `tests/test_evaluator_integration.py` — Searcher + Evaluator smoke (cross-cutting).

**Modified:**
- `nagme/core.py` — Add `Evaluator`, `FunctionEvaluator`, `as_fitness_fn`, `EvaluatorContext`.
- `nagme/__init__.py` — Re-export the new names.
- `nagme/integrations/nasbench201.py` — Add `nb201_synthetic_evaluator()` + `nb201_cached_evaluator(api)` factories (existing closures retained).
- `nagme/integrations/openmythos.py` — Add `openmythos_spectral_evaluator(...)` factory.

**Unchanged (do not touch):**
- `nagme/mapelites.py`, `nagme/router/*` — Evaluator protocol is additive; existing Searcher accepts any `FitnessFn`, which `as_fitness_fn()` produces.
- Legacy `nag_mapelites_qd*.py` — out of scope; that's a P2 task.

---

## Task 1: Define the Evaluator Protocol

**Files:**
- Modify: `nagme/core.py` (append to end of file)
- Test: `tests/test_evaluator_protocol.py` (create)

- [ ] **Step 1: Write the failing test for Protocol runtime-checkability**

Create `tests/test_evaluator_protocol.py`:

```python
"""Evaluator protocol + helper contracts."""

from __future__ import annotations

import pytest

from nagme.core import (
    Evaluator,
    FitnessResult,
    FunctionEvaluator,
    EvaluatorContext,
    as_fitness_fn,
)


class _FakeGenome:
    arch_id = "fake-1"

    def to_dict(self):
        return {"arch_id": self.arch_id}

    @classmethod
    def from_dict(cls, d):
        g = cls()
        g.arch_id = d["arch_id"]
        return g


class _MinimalEvaluator:
    def setup(self) -> None:
        pass

    def evaluate(self, genome):
        return FitnessResult(score=1.0)

    def teardown(self) -> None:
        pass


def test_evaluator_protocol_runtime_checkable():
    assert isinstance(_MinimalEvaluator(), Evaluator)


def test_non_evaluator_rejected_by_isinstance():
    class NotEvaluator:
        def setup(self):
            pass
        # missing evaluate and teardown
    assert not isinstance(NotEvaluator(), Evaluator)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluator_protocol.py -v
```

Expected: ImportError on `Evaluator` (symbol not defined in `nagme.core` yet).

- [ ] **Step 3: Add the Protocol to `nagme/core.py`**

Append to `nagme/core.py`:

```python
from contextlib import AbstractContextManager
from typing import Generic


@runtime_checkable
class Evaluator(Protocol[G]):
    """B6: stateful fitness evaluator with lifecycle hooks.

    Prefer plain FitnessFn for stateless pure functions. Use Evaluator when
    fitness computation needs setup (GPU warm-up, dataset prime, DB connect)
    or teardown (cleanup, flush, close).
    """

    def setup(self) -> None: ...
    def evaluate(self, genome: G) -> FitnessResult: ...
    def teardown(self) -> None: ...
```

- [ ] **Step 4: Run test to verify the Protocol works**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluator_protocol.py::test_evaluator_protocol_runtime_checkable tests/test_evaluator_protocol.py::test_non_evaluator_rejected_by_isinstance -v
```

Expected: 2 passed. (The import of `FunctionEvaluator`, `EvaluatorContext`, `as_fitness_fn` still fails at module load — next tasks fix that. For now run only these two tests.)

- [ ] **Step 5: Commit**

```bash
git add nagme/core.py tests/test_evaluator_protocol.py
git commit -m "feat(core): add Evaluator protocol with setup/evaluate/teardown lifecycle"
```

---

## Task 2: Implement FunctionEvaluator adapter

**Files:**
- Modify: `nagme/core.py`
- Test: `tests/test_evaluator_protocol.py` (append)

- [ ] **Step 1: Append the failing tests**

Append to `tests/test_evaluator_protocol.py`:

```python
def test_function_evaluator_lifts_plain_fitness_fn():
    def fn(g):
        return FitnessResult(score=float(len(g.arch_id)))

    ev = FunctionEvaluator(fn)
    assert isinstance(ev, Evaluator)
    assert ev.evaluate(_FakeGenome()).score == len("fake-1")


def test_function_evaluator_setup_teardown_are_no_ops():
    ev = FunctionEvaluator(lambda g: FitnessResult(score=0.0))
    ev.setup()
    ev.setup()  # idempotent
    ev.teardown()
    ev.teardown()


def test_function_evaluator_does_not_swallow_fitness_fn_exceptions():
    """Raw .evaluate() may raise; the never-raises contract is enforced by
    as_fitness_fn(), not by FunctionEvaluator itself."""

    def fn(g):
        raise RuntimeError("inner boom")

    ev = FunctionEvaluator(fn)
    with pytest.raises(RuntimeError, match="inner boom"):
        ev.evaluate(_FakeGenome())
```

- [ ] **Step 2: Run to verify fails**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluator_protocol.py -v
```

Expected: ImportError on `FunctionEvaluator`.

- [ ] **Step 3: Append FunctionEvaluator to `nagme/core.py`**

```python
class FunctionEvaluator(Generic[G]):
    """Lift a plain FitnessFn into the Evaluator protocol. setup/teardown no-op."""

    def __init__(self, fn: FitnessFn) -> None:
        self._fn = fn

    def setup(self) -> None:
        return None

    def evaluate(self, genome: G) -> FitnessResult:
        return self._fn(genome)

    def teardown(self) -> None:
        return None
```

- [ ] **Step 4: Run the three new tests**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluator_protocol.py -v -k function_evaluator
```

Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add nagme/core.py tests/test_evaluator_protocol.py
git commit -m "feat(core): add FunctionEvaluator to lift FitnessFn into Evaluator protocol"
```

---

## Task 3: Implement as_fitness_fn helper

**Files:**
- Modify: `nagme/core.py`
- Test: `tests/test_evaluator_protocol.py` (append)

- [ ] **Step 1: Append failing tests**

```python
def test_as_fitness_fn_delegates_to_evaluate():
    ev = FunctionEvaluator(lambda g: FitnessResult(score=3.14))
    fn = as_fitness_fn(ev)
    result = fn(_FakeGenome())
    assert result.score == 3.14
    assert result.error is None


def test_as_fitness_fn_catches_exceptions_to_preserve_never_raises_contract():
    def raiser(g):
        raise RuntimeError("boom from evaluator")

    ev = FunctionEvaluator(raiser)
    fn = as_fitness_fn(ev)
    result = fn(_FakeGenome())  # must not raise
    assert result.score == float("-inf")
    assert result.error is not None
    assert "boom from evaluator" in result.error


def test_as_fitness_fn_passes_through_valid_error_results():
    """If evaluate() returns a FitnessResult with error set, as_fitness_fn
    returns it unchanged (does not double-wrap)."""

    ev = FunctionEvaluator(
        lambda g: FitnessResult(score=float("-inf"), error="graceful failure")
    )
    fn = as_fitness_fn(ev)
    result = fn(_FakeGenome())
    assert result.error == "graceful failure"
```

- [ ] **Step 2: Run to verify fails**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluator_protocol.py -v -k as_fitness_fn
```

Expected: ImportError on `as_fitness_fn`.

- [ ] **Step 3: Append `as_fitness_fn` to `nagme/core.py`**

```python
def as_fitness_fn(evaluator: "Evaluator[G]") -> FitnessFn:
    """Wrap an Evaluator's evaluate() as a FitnessFn that never raises.

    Any exception from evaluator.evaluate() becomes a graceful
    FitnessResult(score=-inf, error=repr(exc)). Use this to hand an
    Evaluator to Searcher, which expects FitnessFn semantics.
    """

    def fn(genome):
        try:
            return evaluator.evaluate(genome)
        except Exception as exc:  # boundary: enforce never-raises
            return FitnessResult(
                score=float("-inf"),
                error=f"evaluator raised: {exc!r}",
            )

    return fn
```

- [ ] **Step 4: Run tests**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluator_protocol.py -v -k as_fitness_fn
```

Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add nagme/core.py tests/test_evaluator_protocol.py
git commit -m "feat(core): add as_fitness_fn helper with never-raises guarantee"
```

---

## Task 4: Implement EvaluatorContext

**Files:**
- Modify: `nagme/core.py`
- Test: `tests/test_evaluator_protocol.py` (append)

- [ ] **Step 1: Append failing tests**

```python
def test_evaluator_context_runs_setup_and_teardown():
    calls: list[str] = []

    class TracingEvaluator:
        def setup(self):
            calls.append("setup")

        def evaluate(self, g):
            calls.append("eval")
            return FitnessResult(score=1.0)

        def teardown(self):
            calls.append("teardown")

    with EvaluatorContext(TracingEvaluator()) as fn:
        fn(_FakeGenome())

    assert calls == ["setup", "eval", "teardown"]


def test_evaluator_context_teardown_runs_on_exception():
    calls: list[str] = []

    class TracingEvaluator:
        def setup(self):
            calls.append("setup")

        def evaluate(self, g):
            raise RuntimeError("mid-eval boom")

        def teardown(self):
            calls.append("teardown")

    # as_fitness_fn swallows the RuntimeError, so no exception surfaces.
    # The point is: teardown must still run.
    with EvaluatorContext(TracingEvaluator()) as fn:
        result = fn(_FakeGenome())

    assert result.score == float("-inf")
    assert calls == ["setup", "teardown"]


def test_evaluator_context_teardown_runs_even_when_body_raises():
    calls: list[str] = []

    class TracingEvaluator:
        def setup(self):
            calls.append("setup")

        def evaluate(self, g):
            return FitnessResult(score=1.0)

        def teardown(self):
            calls.append("teardown")

    with pytest.raises(ValueError, match="external"):
        with EvaluatorContext(TracingEvaluator()) as fn:
            fn(_FakeGenome())
            raise ValueError("external")

    assert calls == ["setup", "teardown"]
```

- [ ] **Step 2: Run to verify fails**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluator_protocol.py -v -k evaluator_context
```

Expected: ImportError on `EvaluatorContext`.

- [ ] **Step 3: Append EvaluatorContext to `nagme/core.py`**

```python
class EvaluatorContext(AbstractContextManager, Generic[G]):
    """Context manager that runs setup() on enter and teardown() on exit.

    Yields an `as_fitness_fn(evaluator)`-style FitnessFn so the body can
    drive a Searcher without writing setup/teardown boilerplate.
    """

    def __init__(self, evaluator: "Evaluator[G]") -> None:
        self._evaluator = evaluator

    def __enter__(self) -> FitnessFn:
        self._evaluator.setup()
        return as_fitness_fn(self._evaluator)

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._evaluator.teardown()
        return False  # do not suppress upstream exceptions
```

- [ ] **Step 4: Run tests**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluator_protocol.py -v
```

Expected: all tests in this file pass.

- [ ] **Step 5: Commit**

```bash
git add nagme/core.py tests/test_evaluator_protocol.py
git commit -m "feat(core): add EvaluatorContext for deterministic setup/teardown"
```

---

## Task 5: Re-export new names from nagme package

**Files:**
- Modify: `nagme/__init__.py`

- [ ] **Step 1: Write failing test for importability**

Append to `tests/test_evaluator_protocol.py`:

```python
def test_evaluator_names_are_importable_from_nagme_package():
    from nagme import (
        Evaluator,
        EvaluatorContext,
        FunctionEvaluator,
        as_fitness_fn,
    )

    assert Evaluator is not None
    assert EvaluatorContext is not None
    assert FunctionEvaluator is not None
    assert callable(as_fitness_fn)
```

- [ ] **Step 2: Run to verify fails**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluator_protocol.py -v -k importable
```

Expected: ImportError — nagme/__init__.py does not re-export yet.

- [ ] **Step 3: Update `nagme/__init__.py`**

Replace current contents with:

```python
"""NAGME — MAP-Elites quality-diversity engine over neural architecture spaces."""

from nagme.core import (
    BehaviorFn,
    Evaluator,
    EvaluatorContext,
    FitnessFn,
    FitnessResult,
    FunctionEvaluator,
    Genome,
    Mutator,
    as_fitness_fn,
)
from nagme.mapelites import Grid, Searcher

__all__ = [
    "BehaviorFn",
    "Evaluator",
    "EvaluatorContext",
    "FitnessFn",
    "FitnessResult",
    "FunctionEvaluator",
    "Genome",
    "Grid",
    "Mutator",
    "Searcher",
    "as_fitness_fn",
]

__version__ = "0.1.0"
```

- [ ] **Step 4: Run full test suite to confirm no regressions**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/ -q
```

Expected: 170 baseline + 12 new evaluator-protocol tests = 182 passed.

- [ ] **Step 5: Commit**

```bash
git add nagme/__init__.py tests/test_evaluator_protocol.py
git commit -m "feat(nagme): re-export Evaluator protocol symbols from top-level package"
```

---

## Task 6: Create evaluators package skeleton

**Files:**
- Create: `nagme/evaluators/__init__.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_evaluators_package.py`:

```python
def test_evaluators_package_imports_cleanly():
    import nagme.evaluators  # noqa: F401
```

- [ ] **Step 2: Run to verify fails**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluators_package.py -v
```

Expected: ModuleNotFoundError.

- [ ] **Step 3: Create the package**

Create `nagme/evaluators/__init__.py`:

```python
"""Built-in Evaluator implementations for NAGME.

Every class here satisfies nagme.core.Evaluator. Import only what you need
to keep import-time side effects (e.g. torch) optional.
"""

from nagme.evaluators.synthetic import SyntheticFitness

__all__ = ["SyntheticFitness"]
```

Note: `CachedFitness` and `SpectralProxyFitness` are re-exported after Tasks 8 and 10 respectively. Leave the import list tight for now; update in each later task.

- [ ] **Step 4: Run**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluators_package.py -v
```

Expected: ImportError on `synthetic` — next task fixes it. Skip this assertion; proceed to Task 7 which will make the package fully importable.

- [ ] **Step 5: Commit (deferred until after Task 7 so package actually imports)**

Do not commit yet. Task 7 lands the first concrete evaluator, then commit together.

---

## Task 7: Implement SyntheticFitness

**Files:**
- Create: `nagme/evaluators/synthetic.py`
- Test: `tests/test_evaluators_synthetic.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_evaluators_synthetic.py`:

```python
"""SyntheticFitness: deterministic, seed-driven, suitable for CI + sanity runs."""

from __future__ import annotations

import math

from nagme.core import Evaluator, FitnessResult
from nagme.evaluators import SyntheticFitness


class _Genome:
    def __init__(self, arch_id: str) -> None:
        self.arch_id = arch_id

    def to_dict(self):
        return {"arch_id": self.arch_id}

    @classmethod
    def from_dict(cls, d):
        return cls(d["arch_id"])


def test_synthetic_fitness_is_evaluator():
    assert isinstance(SyntheticFitness(), Evaluator)


def test_synthetic_fitness_is_deterministic_for_same_seed():
    ev1 = SyntheticFitness(seed=42)
    ev2 = SyntheticFitness(seed=42)
    g = _Genome("arch-001")
    assert ev1.evaluate(g).score == ev2.evaluate(g).score


def test_synthetic_fitness_differs_across_seeds():
    g = _Genome("arch-001")
    a = SyntheticFitness(seed=1).evaluate(g).score
    b = SyntheticFitness(seed=2).evaluate(g).score
    assert a != b


def test_synthetic_fitness_differs_across_genomes():
    ev = SyntheticFitness(seed=0)
    assert ev.evaluate(_Genome("a")).score != ev.evaluate(_Genome("b")).score


def test_synthetic_fitness_returns_finite_score():
    ev = SyntheticFitness(seed=0)
    result = ev.evaluate(_Genome("arch-xyz"))
    assert math.isfinite(result.score)
    assert result.error is None


def test_synthetic_fitness_score_in_documented_range():
    """Score stays in [0, 100] so it reads like a val-acc percentage."""
    ev = SyntheticFitness(seed=0)
    for i in range(50):
        result = ev.evaluate(_Genome(f"arch-{i}"))
        assert 0.0 <= result.score <= 100.0


def test_synthetic_fitness_noise_changes_output():
    g = _Genome("arch-001")
    noiseless = SyntheticFitness(seed=0, noise_std=0.0).evaluate(g).score
    noisy = SyntheticFitness(seed=0, noise_std=5.0).evaluate(g).score
    # Different seeds for random module mean same-seed SyntheticFitness with
    # noise != without noise.
    assert noiseless != noisy
```

- [ ] **Step 2: Run to verify fails**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluators_synthetic.py -v
```

Expected: ImportError on `SyntheticFitness`.

- [ ] **Step 3: Implement SyntheticFitness**

Create `nagme/evaluators/synthetic.py`:

```python
"""SyntheticFitness — deterministic pseudo-fitness for tests + sanity runs.

Score is derived from a stable hash of genome.arch_id, mapped to [0, 100].
Optional Gaussian noise models measurement variance without needing a real
training loop.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

from nagme.core import FitnessResult


class SyntheticFitness:
    """Evaluator returning deterministic-per-seed scores from genome.arch_id.

    Suitable for: unit tests, CI smoke runs, MAP-Elites methodology
    experiments where the fitness surface only needs to be reproducible, not
    meaningful.
    """

    def __init__(self, seed: int = 0, noise_std: float = 0.0) -> None:
        self._seed = seed
        self._noise_std = noise_std

    def setup(self) -> None:
        return None

    def evaluate(self, genome: Any) -> FitnessResult:
        # Deterministic base score from hash(seed, arch_id).
        h = hashlib.sha256(f"{self._seed}:{genome.arch_id}".encode()).digest()
        base = int.from_bytes(h[:8], "big") / (2**64) * 100.0

        if self._noise_std > 0.0:
            # Use a per-call rng seeded by (seed, arch_id) so noise is also
            # reproducible.
            rng = random.Random((self._seed, genome.arch_id).__hash__())
            base += rng.gauss(0.0, self._noise_std)
            base = max(0.0, min(100.0, base))

        return FitnessResult(
            score=base,
            metadata={
                "arch_id": genome.arch_id,
                "synthetic": True,
                "seed": self._seed,
                "noise_std": self._noise_std,
            },
        )

    def teardown(self) -> None:
        return None
```

- [ ] **Step 4: Run the synthetic tests + confirm no regressions**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluators_synthetic.py tests/test_evaluators_package.py -v
```

Expected: 7 synthetic tests + 1 package test = 8 passed.

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/ -q
```

Expected: 170 baseline + 12 protocol + 1 package + 7 synthetic = 190 passed.

- [ ] **Step 5: Commit**

```bash
git add nagme/evaluators/__init__.py nagme/evaluators/synthetic.py tests/test_evaluators_package.py tests/test_evaluators_synthetic.py
git commit -m "feat(evaluators): add SyntheticFitness and evaluators package skeleton"
```

---

## Task 8: Implement CachedFitness (generic lookup)

**Files:**
- Create: `nagme/evaluators/cached.py`
- Modify: `nagme/evaluators/__init__.py`
- Test: `tests/test_evaluators_cached.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_evaluators_cached.py`:

```python
"""CachedFitness: lookup-based evaluator with graceful miss handling."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from nagme.core import Evaluator, FitnessResult
from nagme.evaluators import CachedFitness


class _Genome:
    def __init__(self, arch_id: str) -> None:
        self.arch_id = arch_id

    def to_dict(self):
        return {"arch_id": self.arch_id}

    @classmethod
    def from_dict(cls, d):
        return cls(d["arch_id"])


@pytest.fixture
def cache_file(tmp_path: Path) -> Path:
    data = {
        "arch-1": {"val_acc": 85.0, "params": 1_000_000},
        "arch-2": {"val_acc": 91.2, "params": 2_500_000},
    }
    p = tmp_path / "cache.json"
    p.write_text(json.dumps(data))
    return p


def test_cached_fitness_is_evaluator():
    ev = CachedFitness(cache={}, key_fn=lambda g: g.arch_id)
    assert isinstance(ev, Evaluator)


def test_cached_fitness_returns_cached_score():
    cache = {"arch-1": {"val_acc": 87.5}}
    ev = CachedFitness(cache=cache, key_fn=lambda g: g.arch_id, score_key="val_acc")
    result = ev.evaluate(_Genome("arch-1"))
    assert result.score == 87.5
    assert result.error is None


def test_cached_fitness_missing_key_returns_graceful_error():
    ev = CachedFitness(cache={}, key_fn=lambda g: g.arch_id)
    result = ev.evaluate(_Genome("missing-arch"))
    assert result.score == float("-inf")
    assert result.error is not None
    assert "missing-arch" in result.error


def test_cached_fitness_metadata_keys_copied():
    cache = {"arch-1": {"val_acc": 90.0, "params": 1234, "latency": 5.0}}
    ev = CachedFitness(
        cache=cache,
        key_fn=lambda g: g.arch_id,
        metadata_keys=("params", "latency"),
    )
    result = ev.evaluate(_Genome("arch-1"))
    assert result.metadata["params"] == 1234
    assert result.metadata["latency"] == 5.0


def test_cached_fitness_from_json_file(cache_file: Path):
    ev = CachedFitness.from_json_file(cache_file, key_fn=lambda g: g.arch_id)
    assert ev.evaluate(_Genome("arch-1")).score == 85.0
    assert ev.evaluate(_Genome("arch-2")).score == 91.2


def test_cached_fitness_setup_validates_cache_is_dict():
    ev = CachedFitness(cache="not a dict", key_fn=lambda g: g.arch_id)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cache must be a mapping"):
        ev.setup()
```

- [ ] **Step 2: Run to verify fails**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluators_cached.py -v
```

Expected: ImportError on `CachedFitness`.

- [ ] **Step 3: Implement CachedFitness**

Create `nagme/evaluators/cached.py`:

```python
"""CachedFitness — evaluator that looks up fitness in a pre-computed table.

Designed for NAS-Bench-201, NATS-Bench, and any custom cache where evaluating
a new genome means dict-lookup, not training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

from nagme.core import FitnessResult


class CachedFitness:
    """Evaluator backed by a dict-like cache.

    The cache maps a string key (derived from the genome via `key_fn`) to a
    dict of metrics. `score_key` selects the scalar used as fitness.
    """

    def __init__(
        self,
        cache: Mapping[str, Mapping[str, Any]],
        key_fn: Callable[[Any], str],
        score_key: str = "val_acc",
        metadata_keys: tuple[str, ...] = (),
    ) -> None:
        self._cache = cache
        self._key_fn = key_fn
        self._score_key = score_key
        self._metadata_keys = metadata_keys

    def setup(self) -> None:
        if not isinstance(self._cache, Mapping):
            raise TypeError(
                f"cache must be a mapping, got {type(self._cache).__name__}"
            )

    def evaluate(self, genome: Any) -> FitnessResult:
        key = self._key_fn(genome)
        entry = self._cache.get(key)
        if entry is None:
            return FitnessResult(
                score=float("-inf"),
                error=f"cache miss: key={key!r}",
            )
        if self._score_key not in entry:
            return FitnessResult(
                score=float("-inf"),
                error=f"score_key {self._score_key!r} missing for key={key!r}",
            )
        metadata = {"arch_id": genome.arch_id, "cache_key": key}
        for mk in self._metadata_keys:
            if mk in entry:
                metadata[mk] = entry[mk]
        return FitnessResult(score=float(entry[self._score_key]), metadata=metadata)

    def teardown(self) -> None:
        return None

    @classmethod
    def from_json_file(
        cls,
        path: Path | str,
        key_fn: Callable[[Any], str],
        score_key: str = "val_acc",
        metadata_keys: tuple[str, ...] = (),
    ) -> "CachedFitness":
        """Load cache from a JSON file where top-level keys are cache keys."""
        data = json.loads(Path(path).read_text())
        if not isinstance(data, dict):
            raise ValueError(f"expected top-level dict in {path}, got {type(data)}")
        return cls(cache=data, key_fn=key_fn, score_key=score_key,
                   metadata_keys=metadata_keys)
```

- [ ] **Step 4: Re-export from evaluators package**

Update `nagme/evaluators/__init__.py`:

```python
"""Built-in Evaluator implementations for NAGME."""

from nagme.evaluators.cached import CachedFitness
from nagme.evaluators.synthetic import SyntheticFitness

__all__ = ["CachedFitness", "SyntheticFitness"]
```

- [ ] **Step 5: Run tests**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluators_cached.py -v
```

Expected: 6 passed.

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/ -q
```

Expected: 190 + 6 = 196 passed.

- [ ] **Step 6: Commit**

```bash
git add nagme/evaluators/cached.py nagme/evaluators/__init__.py tests/test_evaluators_cached.py
git commit -m "feat(evaluators): add CachedFitness with JSON-file factory"
```

---

## Task 9: Add CachedFitness.from_nb201 classmethod

**Files:**
- Modify: `nagme/evaluators/cached.py`
- Test: `tests/test_evaluators_cached.py` (append)

- [ ] **Step 1: Append failing test**

Append to `tests/test_evaluators_cached.py`:

```python
def test_cached_fitness_from_nb201_wraps_nats_api():
    """from_nb201 wraps a NATS-Bench-like API object.

    We mock the API since requiring the 2GB download in CI is impractical.
    The contract: API must expose query_index_by_arch + get_more_info,
    and CachedFitness.from_nb201 turns it into an Evaluator that looks
    up by genome.to_arch_str().
    """

    class _MockApi:
        def query_index_by_arch(self, arch_str: str) -> int:
            return {"nb201:foo": 42, "nb201:bar": -1}.get(arch_str, -1)

        def get_more_info(self, idx, dataset, hp, is_random):
            return {"test-accuracy": 88.7, "params": 1.5e6}

    class _Nb201Genome:
        def __init__(self, arch_str: str, arch_id: str):
            self._arch_str = arch_str
            self.arch_id = arch_id

        def to_arch_str(self) -> str:
            return self._arch_str

        def to_dict(self):
            return {"arch_id": self.arch_id}

        @classmethod
        def from_dict(cls, d):
            return cls("", d["arch_id"])

    ev = CachedFitness.from_nb201(_MockApi(), dataset="cifar10")
    ev.setup()

    hit = ev.evaluate(_Nb201Genome("nb201:foo", "arch-foo"))
    assert hit.score == 88.7
    assert hit.error is None
    assert hit.metadata["dataset"] == "cifar10"

    miss = ev.evaluate(_Nb201Genome("nb201:unknown", "arch-x"))
    assert miss.score == float("-inf")
    assert miss.error is not None
```

- [ ] **Step 2: Run to verify fails**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluators_cached.py::test_cached_fitness_from_nb201_wraps_nats_api -v
```

Expected: AttributeError: CachedFitness has no attribute `from_nb201`.

- [ ] **Step 3: Implement from_nb201**

Append to `nagme/evaluators/cached.py`:

```python
    @classmethod
    def from_nb201(
        cls,
        api: Any,
        dataset: str = "cifar10",
        metric: str = "test-accuracy",
        epoch: int = 200,
    ) -> "CachedFitness":
        """Wrap a NATS-Bench-style API into a CachedFitness evaluator.

        The API must expose:
          * query_index_by_arch(arch_str) -> int (returns <0 on miss)
          * get_more_info(idx, dataset, hp, is_random) -> dict

        Genomes passed to evaluate() must expose a .to_arch_str() method.
        dataset/metric/epoch are embedded in each result's metadata.
        """

        class _Nb201Cache(Mapping):
            """Lazy Mapping that defers lookups to the NATS-Bench API."""

            def __getitem__(self, arch_str: str) -> dict:
                idx = api.query_index_by_arch(arch_str)
                if idx < 0:
                    raise KeyError(arch_str)
                entry = api.get_more_info(idx, dataset, hp=epoch, is_random=False)
                # Inject constants so parent.evaluate can surface them via
                # metadata_keys — no need for a separate wrapper layer.
                return {**entry, "dataset": dataset, "metric": metric, "epoch": epoch}

            def __iter__(self):  # Mapping requires it; unused
                return iter(())

            def __len__(self):
                return 0

            def get(self, key, default=None):
                try:
                    return self[key]
                except KeyError:
                    return default

        return cls(
            cache=_Nb201Cache(),
            key_fn=lambda g: g.to_arch_str(),
            score_key=metric,
            metadata_keys=("params", "dataset", "metric", "epoch"),
        )
```

- [ ] **Step 4: Run tests**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluators_cached.py -v
```

Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add nagme/evaluators/cached.py tests/test_evaluators_cached.py
git commit -m "feat(evaluators): add CachedFitness.from_nb201 for NATS-Bench wrapping"
```

---

## Task 10: Implement SpectralProxyFitness

**Files:**
- Create: `nagme/evaluators/spectral_proxy.py`
- Modify: `nagme/evaluators/__init__.py`
- Test: `tests/test_evaluators_spectral_proxy.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_evaluators_spectral_proxy.py`:

```python
"""SpectralProxyFitness: short-training proxy on a toy model.

These tests require torch. If torch is missing they skip; they do NOT
require a GPU (device="cpu" by default).
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from nagme.core import Evaluator, FitnessResult
from nagme.evaluators import SpectralProxyFitness


class _ToyGenome:
    def __init__(self, hidden: int = 16) -> None:
        self.hidden = hidden
        self.arch_id = f"toy-h{hidden}"

    def to_dict(self):
        return {"hidden": self.hidden, "arch_id": self.arch_id}

    @classmethod
    def from_dict(cls, d):
        g = cls(hidden=d["hidden"])
        g.arch_id = d["arch_id"]
        return g


def _toy_model_factory(genome: _ToyGenome) -> "torch.nn.Module":
    return torch.nn.Sequential(
        torch.nn.Linear(8, genome.hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(genome.hidden, 2),
    )


def _toy_dataset_factory():
    x = torch.randn(64, 8)
    y = torch.randint(0, 2, (64,))
    ds = torch.utils.data.TensorDataset(x, y)
    return torch.utils.data.DataLoader(ds, batch_size=16)


def test_spectral_proxy_is_evaluator():
    ev = SpectralProxyFitness(
        model_factory=_toy_model_factory,
        dataset_factory=_toy_dataset_factory,
        num_steps=5,
        device="cpu",
    )
    assert isinstance(ev, Evaluator)


def test_spectral_proxy_returns_finite_score_on_toy_model():
    ev = SpectralProxyFitness(
        model_factory=_toy_model_factory,
        dataset_factory=_toy_dataset_factory,
        num_steps=5,
        device="cpu",
    )
    ev.setup()
    result = ev.evaluate(_ToyGenome(hidden=8))
    ev.teardown()
    assert math.isfinite(result.score)
    assert result.error is None
    assert "spectral_max_history" in result.metadata
    assert len(result.metadata["spectral_max_history"]) == 5


def test_spectral_proxy_aborts_when_threshold_exceeded():
    """A pathological genome can push spectral_max above the abort threshold
    early. With threshold=1e-6, even a well-behaved toy model aborts after
    step 1 because ReLU activations will have spectral norm > 1e-6."""
    ev = SpectralProxyFitness(
        model_factory=_toy_model_factory,
        dataset_factory=_toy_dataset_factory,
        num_steps=20,
        abort_threshold=1e-6,
        device="cpu",
    )
    ev.setup()
    result = ev.evaluate(_ToyGenome(hidden=8))
    ev.teardown()
    assert result.metadata.get("aborted") is True
    assert len(result.metadata["spectral_max_history"]) < 20


def test_spectral_proxy_exception_in_model_factory_is_caught_by_as_fitness_fn():
    """If model_factory raises, evaluate() propagates (per spec), but
    as_fitness_fn wraps. Test the latter since that's how Searcher uses it."""
    from nagme.core import as_fitness_fn

    def bad_factory(g):
        raise ValueError("bad config")

    ev = SpectralProxyFitness(
        model_factory=bad_factory,
        dataset_factory=_toy_dataset_factory,
        num_steps=5,
        device="cpu",
    )
    fn = as_fitness_fn(ev)
    result = fn(_ToyGenome(hidden=8))
    assert result.score == float("-inf")
    assert "bad config" in (result.error or "")
```

- [ ] **Step 2: Run to verify fails**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluators_spectral_proxy.py -v
```

Expected: ImportError on `SpectralProxyFitness`.

- [ ] **Step 3: Implement SpectralProxyFitness**

Create `nagme/evaluators/spectral_proxy.py`:

```python
"""SpectralProxyFitness — short-training proxy using hidden-state spectral norm.

Lifted from nagme/integrations/openmythos.py + IMPLEMENTATION_PLAN.md §A4.
Trains a model for num_steps, records the spectral norm of the hidden-state
Gram matrix at each step, aborts early if it blows up. Returns:

    score = -spectral_max  (lower spectral_max = better generalization proxy)
    metadata = {spectral_max_history, aborted, final_loss, batch_size_used}

The negative sign is so MAP-Elites' "maximize fitness" rule selects stable
(low spectral_max) architectures.
"""

from __future__ import annotations

from typing import Any, Callable

from nagme.core import FitnessResult

try:  # lazy torch import — evaluator class still constructible without torch
    import torch
    from torch.utils.data import DataLoader

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


class SpectralProxyFitness:
    """Short-training proxy evaluator.

    Contract:
      * Score = -spectral_max over all observed steps (so higher is better).
      * On CUDA OOM, halves batch_size once and retries; reports batch_size_used.
      * Aborts if spectral_max exceeds abort_threshold; still returns a valid
        FitnessResult with metadata.aborted=True.
      * Never raises from evaluate(); wrap model_factory / dataset_factory
        exceptions into FitnessResult(error=...) only when called via
        as_fitness_fn (Searcher path). Direct calls may raise for debugging.
    """

    def __init__(
        self,
        model_factory: Callable[[Any], Any],
        dataset_factory: Callable[[], Any],
        num_steps: int = 500,
        abort_threshold: float = 50.0,
        device: str = "cuda",
        learning_rate: float = 1e-3,
    ) -> None:
        if not _HAS_TORCH:
            raise ImportError(
                "SpectralProxyFitness requires torch. Install with "
                "`pip install 'nagme[vision]'` or `pip install torch`."
            )
        self._model_factory = model_factory
        self._dataset_factory = dataset_factory
        self._num_steps = num_steps
        self._abort_threshold = abort_threshold
        self._device = device
        self._lr = learning_rate

    def setup(self) -> None:
        return None

    def evaluate(self, genome: Any) -> FitnessResult:
        model = self._model_factory(genome).to(self._device)
        dataloader = self._dataset_factory()
        return self._run(model, dataloader, genome, batch_size=None)

    def _run(
        self,
        model: Any,
        dataloader: Any,
        genome: Any,
        batch_size: int | None,
    ) -> FitnessResult:
        optimizer = torch.optim.Adam(model.parameters(), lr=self._lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        spectral_history: list[float] = []
        aborted = False
        final_loss = float("nan")

        data_iter = iter(dataloader)
        try:
            for step in range(self._num_steps):
                try:
                    x, y = next(data_iter)
                except StopIteration:
                    data_iter = iter(dataloader)
                    x, y = next(data_iter)

                x, y = x.to(self._device), y.to(self._device)
                optimizer.zero_grad()
                logits = model(x)
                loss = loss_fn(logits, y)
                loss.backward()
                optimizer.step()
                final_loss = float(loss.detach())

                with torch.no_grad():
                    # Spectral norm of Gram matrix of logits; a cheap proxy.
                    gram = logits.detach().T @ logits.detach()
                    sv = torch.linalg.svdvals(gram)
                    spectral_max = float(sv.max())
                spectral_history.append(spectral_max)

                if spectral_max > self._abort_threshold:
                    aborted = True
                    break
        except RuntimeError as exc:  # CUDA OOM path
            if "out of memory" in str(exc).lower() and batch_size is None:
                # One retry at halved batch size.
                torch.cuda.empty_cache() if self._device.startswith("cuda") else None
                new_bs = max(1, dataloader.batch_size // 2)
                new_loader = DataLoader(
                    dataloader.dataset,
                    batch_size=new_bs,
                    shuffle=True,
                )
                return self._run(model, new_loader, genome, batch_size=new_bs)
            raise

        spectral_max_overall = max(spectral_history) if spectral_history else float("inf")
        return FitnessResult(
            score=-spectral_max_overall,
            metadata={
                "arch_id": genome.arch_id,
                "spectral_max_history": spectral_history,
                "aborted": aborted,
                "final_loss": final_loss,
                "batch_size_used": batch_size if batch_size is not None else dataloader.batch_size,
                "num_steps_completed": len(spectral_history),
            },
        )

    def teardown(self) -> None:
        if _HAS_TORCH and self._device.startswith("cuda"):
            torch.cuda.empty_cache()
```

- [ ] **Step 4: Update evaluators package re-exports**

Update `nagme/evaluators/__init__.py`:

```python
"""Built-in Evaluator implementations for NAGME."""

from nagme.evaluators.cached import CachedFitness
from nagme.evaluators.synthetic import SyntheticFitness

# SpectralProxyFitness lazy-imports torch; attempt it but don't break on miss.
try:
    from nagme.evaluators.spectral_proxy import SpectralProxyFitness
    _HAS_SPECTRAL = True
except ImportError:
    _HAS_SPECTRAL = False
    SpectralProxyFitness = None  # type: ignore[assignment]

__all__ = ["CachedFitness", "SpectralProxyFitness", "SyntheticFitness"]
```

- [ ] **Step 5: Run tests**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluators_spectral_proxy.py -v
```

Expected: 4 passed (or skipped if torch missing — CI should have torch per pyproject.toml).

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/ -q
```

Expected: 196 + 1 (Task 9 from_nb201) + 4 spectral = 201 passed.

- [ ] **Step 6: Commit**

```bash
git add nagme/evaluators/spectral_proxy.py nagme/evaluators/__init__.py tests/test_evaluators_spectral_proxy.py
git commit -m "feat(evaluators): add SpectralProxyFitness with CUDA-OOM fallback"
```

---

## Task 11: Expose evaluator factories from nasbench201 integration

**Files:**
- Modify: `nagme/integrations/nasbench201.py`
- Test: `tests/test_nasbench201_evaluators.py` (create)

- [ ] **Step 1: Write the failing test**

Create `tests/test_nasbench201_evaluators.py`:

```python
"""Factory functions in nasbench201 that return Evaluator instances."""

from __future__ import annotations

from nagme.core import Evaluator, FitnessResult
from nagme.integrations.nasbench201 import (
    NB201Genome,
    nb201_synthetic_evaluator,
    nb201_cached_evaluator,
)


def test_nb201_synthetic_evaluator_is_evaluator():
    ev = nb201_synthetic_evaluator()
    assert isinstance(ev, Evaluator)


def test_nb201_synthetic_evaluator_scores_valid_genome():
    ev = nb201_synthetic_evaluator()
    g = NB201Genome.random(seed=0)
    result = ev.evaluate(g)
    # Synthetic proxy is in [50, 95] for valid cells, -inf for disconnected.
    assert result.score > 0 or result.error is not None


def test_nb201_cached_evaluator_wraps_api():
    class _MockApi:
        def query_index_by_arch(self, arch_str):
            return 0

        def get_more_info(self, idx, dataset, hp, is_random):
            return {"test-accuracy": 93.4}

    ev = nb201_cached_evaluator(_MockApi())
    assert isinstance(ev, Evaluator)
    ev.setup()
    g = NB201Genome.random(seed=0)
    result = ev.evaluate(g)
    assert result.score == 93.4
```

- [ ] **Step 2: Run to verify fails**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_nasbench201_evaluators.py -v
```

Expected: ImportError on `nb201_synthetic_evaluator` / `nb201_cached_evaluator`.

- [ ] **Step 3: Append factories to `nagme/integrations/nasbench201.py`**

Find the existing `synthetic_fitness` and `cached_fitness` definitions (around lines 180 and 214). Append after them:

```python
def nb201_synthetic_evaluator():
    """Return a SyntheticFitness-style evaluator wrapping the legacy closure."""
    from nagme.core import FunctionEvaluator

    return FunctionEvaluator(synthetic_fitness)


def nb201_cached_evaluator(
    api: Any,
    dataset: Literal["cifar10", "cifar100", "ImageNet16-120"] = "cifar10",
    metric: Literal["test-accuracy", "valid-accuracy"] = "test-accuracy",
    epoch: int = 200,
):
    """Return a CachedFitness evaluator wrapping the NATS-Bench API."""
    from nagme.evaluators import CachedFitness

    return CachedFitness.from_nb201(api=api, dataset=dataset, metric=metric, epoch=epoch)
```

- [ ] **Step 4: Run tests**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_nasbench201_evaluators.py -v
PYTHONIOENCODING=utf-8 py -m pytest tests/ -q
```

Expected: 3 new tests pass; total 201 + 3 = 204 passed. No regressions.

- [ ] **Step 5: Commit**

```bash
git add nagme/integrations/nasbench201.py tests/test_nasbench201_evaluators.py
git commit -m "feat(integrations): expose nb201_synthetic_evaluator + nb201_cached_evaluator"
```

---

## Task 12: Expose SpectralProxyFitness factory from openmythos integration

**Files:**
- Modify: `nagme/integrations/openmythos.py`
- Test: `tests/test_openmythos_evaluator.py` (create)

- [ ] **Step 1: Write the failing test**

Create `tests/test_openmythos_evaluator.py`:

```python
"""Factory: openmythos_spectral_evaluator wraps SpectralProxyFitness with
OpenMythos-specific model_factory + dataset_factory defaults.

Full OpenMythos tests require the package to be installed; this test only
verifies the factory returns an Evaluator-conformant object given stub
factories (so it runs in CI without OpenMythos).
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from nagme.core import Evaluator
from nagme.integrations.openmythos import openmythos_spectral_evaluator


def test_openmythos_spectral_evaluator_is_evaluator():
    def stub_model(genome):
        import torch

        return torch.nn.Linear(8, 2)

    def stub_dataset():
        import torch

        x = torch.randn(32, 8)
        y = torch.randint(0, 2, (32,))
        ds = torch.utils.data.TensorDataset(x, y)
        return torch.utils.data.DataLoader(ds, batch_size=8)

    ev = openmythos_spectral_evaluator(
        model_factory=stub_model,
        dataset_factory=stub_dataset,
        num_steps=3,
        device="cpu",
    )
    assert isinstance(ev, Evaluator)
```

- [ ] **Step 2: Run to verify fails**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_openmythos_evaluator.py -v
```

Expected: ImportError on `openmythos_spectral_evaluator`.

- [ ] **Step 3: Append factory to `nagme/integrations/openmythos.py`**

Add to the end of `nagme/integrations/openmythos.py`:

```python
def openmythos_spectral_evaluator(
    model_factory,
    dataset_factory,
    num_steps: int = 500,
    abort_threshold: float = 50.0,
    device: str = "cuda",
    learning_rate: float = 1e-3,
):
    """Return a SpectralProxyFitness evaluator configured for OpenMythos.

    model_factory: Callable[MythosGenome, torch.nn.Module] — builds the model.
    dataset_factory: Callable[[], DataLoader] — supplies pretraining data.

    Defaults match IMPLEMENTATION_PLAN.md §A4 (500 steps, threshold 50.0).
    """
    from nagme.evaluators import SpectralProxyFitness

    if SpectralProxyFitness is None:  # torch missing
        raise ImportError(
            "openmythos_spectral_evaluator requires torch. "
            "pip install 'nagme[vision]' or `pip install torch`."
        )
    return SpectralProxyFitness(
        model_factory=model_factory,
        dataset_factory=dataset_factory,
        num_steps=num_steps,
        abort_threshold=abort_threshold,
        device=device,
        learning_rate=learning_rate,
    )
```

- [ ] **Step 4: Run tests**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_openmythos_evaluator.py -v
PYTHONIOENCODING=utf-8 py -m pytest tests/ -q
```

Expected: 1 new test + 204 previous = 205 passed.

- [ ] **Step 5: Commit**

```bash
git add nagme/integrations/openmythos.py tests/test_openmythos_evaluator.py
git commit -m "feat(integrations): add openmythos_spectral_evaluator factory"
```

---

## Task 13: End-to-end smoke test — Searcher driven by Evaluator

**Files:**
- Create: `tests/test_evaluator_integration.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_evaluator_integration.py`:

```python
"""Integration smoke: Searcher + Evaluator + Grid + EvaluatorContext
round-trip. Verifies the whole Evaluator foundation works end-to-end.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

import pytest

from nagme import (
    Evaluator,
    EvaluatorContext,
    FitnessResult,
    FunctionEvaluator,
    Grid,
    Searcher,
    as_fitness_fn,
)
from nagme.evaluators import SyntheticFitness


class IntGenome:
    """Minimal Genome implementation for the smoke test."""

    def __init__(self, value: int) -> None:
        self.value = value
        self.arch_id = hashlib.sha1(str(value).encode()).hexdigest()[:8]

    def to_dict(self):
        return {"value": self.value, "arch_id": self.arch_id}

    @classmethod
    def from_dict(cls, d):
        g = cls(d["value"])
        g.arch_id = d["arch_id"]
        return g


class IntMutator:
    def mutate(self, genome: IntGenome) -> IntGenome:
        delta = random.choice([-1, 1])
        return IntGenome(value=genome.value + delta)


def int_behavior(g: IntGenome) -> tuple[float, ...]:
    return (float(g.value % 10),)


def test_searcher_with_evaluator_context_runs_and_improves():
    random.seed(0)
    ev = SyntheticFitness(seed=7)
    grid = Grid(behavior_dims=1, resolution=10, behavior_bounds=[(0.0, 10.0)])

    with EvaluatorContext(ev) as fitness_fn:
        searcher = Searcher(
            grid=grid,
            mutator=IntMutator(),
            behavior_fn=int_behavior,
            fitness_fn=fitness_fn,
        )
        seeds = [IntGenome(value=i) for i in range(5)]
        init_stats = searcher.initialize(seeds)
        assert init_stats["accepted"] >= 1

        final_stats = searcher.run(num_iterations=20, log_every=0)

    assert final_stats["num_elites"] >= 1
    assert final_stats["total_evaluations"] >= 20


def test_function_evaluator_integrates_with_searcher():
    """A plain FitnessFn lifted via FunctionEvaluator must work identically
    to handing the raw FitnessFn directly."""
    random.seed(0)

    def plain_fn(g):
        return FitnessResult(score=float(g.value))

    ev = FunctionEvaluator(plain_fn)
    grid = Grid(behavior_dims=1, resolution=5, behavior_bounds=[(0.0, 10.0)])

    searcher = Searcher(
        grid=grid,
        mutator=IntMutator(),
        behavior_fn=int_behavior,
        fitness_fn=as_fitness_fn(ev),
    )
    searcher.initialize([IntGenome(value=i) for i in range(5)])
    stats = searcher.run(num_iterations=10, log_every=0)
    assert stats["num_elites"] >= 1


def test_evaluator_context_survives_grid_persistence_roundtrip(tmp_path: Path):
    """Grid saved during a Searcher run can be reloaded and the run
    resumed with the same Evaluator."""
    random.seed(0)
    ev = SyntheticFitness(seed=3)
    grid = Grid(
        behavior_dims=1,
        resolution=5,
        behavior_bounds=[(0.0, 10.0)],
        genome_cls=IntGenome,
    )

    with EvaluatorContext(ev) as fitness_fn:
        searcher = Searcher(grid, IntMutator(), int_behavior, fitness_fn)
        searcher.initialize([IntGenome(value=i) for i in range(5)])
        searcher.run(num_iterations=10, log_every=0)

    path = tmp_path / "grid.json"
    grid.save_json(path)
    reloaded = Grid.load_json(path, IntGenome)
    assert reloaded.stats()["num_elites"] == grid.stats()["num_elites"]
```

- [ ] **Step 2: Run to verify passes (this should already work since all dependencies are in place)**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/test_evaluator_integration.py -v
```

Expected: 3 passed. If any fail, the bug is in Tasks 1–10 — go back and fix the root cause; do not patch symptoms in this test.

- [ ] **Step 3: Run the full suite**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/ -q
```

Expected: 205 + 3 = 208 passed. No skipped that weren't skipped before.

- [ ] **Step 4: Commit**

```bash
git add tests/test_evaluator_integration.py
git commit -m "test(evaluators): add end-to-end Searcher+Evaluator integration smoke"
```

---

## Task 14: Finalize — update README + bump version marker

**Files:**
- Modify: `README.md`
- Modify: `nagme/__init__.py`

- [ ] **Step 1: Add a short "Evaluators" section to `README.md`**

Find the existing "Core API" or similar section and add after it:

```markdown
## Evaluators

Fitness is produced by an `Evaluator`: a stateful object with `setup()`,
`evaluate(genome)`, and `teardown()` lifecycle hooks. Three built-ins ship
with NAGME:

- `SyntheticFitness` — deterministic pseudo-fitness from a seed, for tests
  and sanity runs.
- `CachedFitness` — dict-lookup fitness. `CachedFitness.from_nb201(api)`
  wraps NATS-Bench.
- `SpectralProxyFitness` — short-training spectral-norm proxy for neural
  architectures (requires `nagme[vision]` for torch).

Use with `EvaluatorContext` to get deterministic setup/teardown around a
`Searcher.run(...)` call.

Plain `FitnessFn` closures still work; lift them with `FunctionEvaluator(fn)`
if you want uniform typing.
```

- [ ] **Step 2: Bump `__version__` to mark the P0 milestone**

Edit `nagme/__init__.py`:

```python
__version__ = "0.1.0-p0"
```

- [ ] **Step 3: Run the full test suite one last time**

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/ -q
```

Expected: 208 passed.

- [ ] **Step 4: Commit**

```bash
git add README.md nagme/__init__.py
git commit -m "docs(readme): document Evaluator foundation; bump version to 0.1.0-p0"
```

---

## Verification Ritual (post-plan)

Run to confirm the P0 milestone:

```bash
# 1. Full test suite green.
PYTHONIOENCODING=utf-8 py -m pytest tests/ -q
# Expected: 208 passed.

# 2. Import surface intact.
PYTHONIOENCODING=utf-8 py -c "from nagme import Evaluator, EvaluatorContext, FunctionEvaluator, as_fitness_fn; from nagme.evaluators import SyntheticFitness, CachedFitness, SpectralProxyFitness; print('ok')"
# Expected: ok

# 3. Backward compat — legacy router tests still green.
PYTHONIOENCODING=utf-8 py -m pytest tests/test_router_archive.py tests/test_router_behavior.py -q
# Expected: 49 passed.

# 4. Git log shows 14 focused commits.
git log --oneline -n 14
```

## What's next (Plans B and C)

- **Plan B (P1):** runners (`nagme/runners/`), CLI (`nagme/cli.py`), LM-layer integration tests. Depends on P0 done.
- **Plan C (P2):** legacy cleanup, archive format bridge, examples expansion, docs site, CI workflow. Independent of P1 tracks; can run in parallel.
- **P3** (benchmark suite) is deferred until after the workshop paper lands.
