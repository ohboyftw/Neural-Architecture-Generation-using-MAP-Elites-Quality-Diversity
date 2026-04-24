# NAGME v0.1 — P1 Runtime + CLI + Test Debt Implementation Plan

> **For agentic workers:** This plan is split into 3 streams designed for parallel execution via `psmux orchestrate`. Each stream is a self-contained contract — read your stream section end-to-end before touching code.

**Goal:** Complete the runtime infrastructure (parallel runners + CLI entrypoint) and close the LM-layer test-coverage gap so v0.1 ships with a usable production surface.

**Architecture:** Runners wrap the existing `Evaluator` protocol (P0) with batch-evaluation semantics. CLI reads YAML config → instantiates protocol-conformant objects → drives `Searcher.run()`. LM-layer tests use a pickleable `FakeLM` fixture that returns canned JSON responses — no real LM calls in CI.

**Tech Stack:** Python 3.10+, Pydantic v2, click 8+, pyyaml 6+, pytest, stdlib `multiprocessing`. Modal is optional (gated behind `nagme[modal]` extra).

**Baseline:** 225 tests passing as of commit `ffe5191` (P0 complete). Confirm green before starting:

```bash
PYTHONIOENCODING=utf-8 py -m pytest tests/ -q
```

---

## Stream A — Runners + CLI (Sequential)

**Branch:** `stream-a-runners-cli`
**Order:** P1.1 Runners must land before P1.2 CLI (the CLI's `--runner` flag depends on the module existing).

### P1.1 Runners

**Files:**
- Create: `nagme/runners/__init__.py` — re-exports `Runner`, `SerialRunner`, `ProcessPoolRunner`, `ModalRunner`.
- Create: `nagme/runners/base.py` — `Runner` Protocol (`evaluate_batch(genomes, evaluator) -> list[FitnessResult]`).
- Create: `nagme/runners/serial.py` — `SerialRunner`, ~40 LOC.
- Create: `nagme/runners/process_pool.py` — `ProcessPoolRunner`, ~120 LOC.
- Create: `nagme/runners/modal_runner.py` — `ModalRunner`, ~90 LOC, `try: import modal except ImportError` gate.
- Modify: `nagme/mapelites.py` — add optional `runner: Runner | None = None` to `Searcher.__init__`; if set, `Searcher.step_batch(n)` uses it.
- Modify: `nagme/__init__.py` — add `Runner`, `SerialRunner`, `ProcessPoolRunner` to `__all__`.
- Test: `tests/test_runners.py` — ~120 LOC.

**Runner contract (`base.py`):**

```python
from typing import Protocol, runtime_checkable, TypeVar
from nagme.core import Evaluator, FitnessResult, Genome

G = TypeVar("G", bound=Genome)


@runtime_checkable
class Runner(Protocol[G]):
    """Batch-evaluation backend for a Searcher.

    Contract:
      * evaluate_batch is order-preserving: results[i] matches genomes[i].
      * Worker exceptions become FitnessResult(score=-inf, error=...); never raise.
      * Implementations must be safe to call repeatedly without re-setup.
    """

    def evaluate_batch(
        self, genomes: list[G], evaluator: Evaluator[G]
    ) -> list[FitnessResult]: ...
```

**SerialRunner (`serial.py`):**

```python
from nagme.core import Evaluator, FitnessResult, as_fitness_fn
from nagme.runners.base import Runner


class SerialRunner:
    """Sequential evaluation. Default — no concurrency bugs by construction."""

    def evaluate_batch(self, genomes, evaluator: Evaluator) -> list[FitnessResult]:
        fn = as_fitness_fn(evaluator)
        return [fn(g) for g in genomes]
```

**ProcessPoolRunner (`process_pool.py`):** Use `concurrent.futures.ProcessPoolExecutor`. Each worker calls `evaluator.setup()` once via an initializer, `evaluator.evaluate(genome)` per task. Evaluator + genomes must be picklable. On worker death, return `FitnessResult(score=-inf, error="worker died: {pid}")`. Order preservation: submit with indexed futures, reassemble by index.

**ModalRunner (`modal_runner.py`):** Lazy-import `modal`; if missing, `__init__` raises `ImportError("pip install 'nagme[modal]'")`. Each `evaluate_batch` call spawns N Modal function invocations in parallel via `modal.Function.map`. Timeout per call = configurable (default 600s); timeout → graceful error result.

**Acceptance tests (`tests/test_runners.py`):**

1. `SerialRunner(...)` ≡ calling `evaluator.evaluate(g)` in a loop.
2. `ProcessPoolRunner(num_workers=2)` with `SyntheticFitness` produces identical results to serial (determinism check).
3. A worker that raises → error FitnessResult, no propagation.
4. Order preservation: `evaluate_batch([g1, g2, g3, g4])` results align by index even when worker finish times are scrambled.
5. `ModalRunner` constructor raises `ImportError` with helpful message when modal is missing (skipped otherwise).
6. Runner protocol runtime-checkable: `isinstance(SerialRunner(), Runner) is True`.

**Commit:**

```
feat(runners): add Runner protocol + Serial/ProcessPool/Modal implementations
```

---

### P1.2 CLI

**Depends on:** P1.1 Runners must be merged/available in the branch.

**Files:**
- Create: `nagme/__main__.py` — `from nagme.cli import main; main()`.
- Create: `nagme/cli.py` — click commands, ~150 LOC.
- Create: `nagme/configs/__init__.py` — empty.
- Create: `nagme/configs/schema.py` — `RunConfig` Pydantic model, ~80 LOC.
- Modify: `pyproject.toml` — add `click>=8`, `pyyaml>=6` to core deps; add `[project.scripts] nagme = "nagme.cli:main"`.
- Test: `tests/test_cli.py` — ~120 LOC + `tests/fixtures/tiny_run.yaml`.

**RunConfig schema (`configs/schema.py`):**

```python
from pathlib import Path
from typing import Any, Literal
from pydantic import BaseModel


class GridConfig(BaseModel):
    behavior_dims: int
    resolution: int = 10
    behavior_bounds: list[tuple[float, float]] | None = None


class RunConfig(BaseModel):
    search_space: Literal["nagme_native", "openmythos", "nb201", "scaffold"] | str
    evaluator: Literal["synthetic", "cached", "spectral_proxy"] | str
    evaluator_args: dict[str, Any] = {}
    grid: GridConfig
    runner: Literal["serial", "process_pool", "modal"] = "serial"
    runner_args: dict[str, Any] = {}
    num_iterations: int
    seed_count: int = 10
    log_every: int = 10
    output_dir: Path
    resume_from: Path | None = None
```

**CLI commands:**

- `nagme run --config run.yaml [--resume path]` — load config → build Evaluator + Mutator + BehaviorFn → Searcher.run() → save `output_dir/grid.json` every `log_every * 10` iterations + on exit.
- `nagme eval --genome genome.json --evaluator cached --cache nb201.pt` — one-shot evaluation.
- `nagme stats --grid grid.json` — print coverage / qd_score / top_k to stdout.
- `nagme bridge-archive --from grid.json --to bridllm.sqlite` — delegates to `nagme.archive_bridge` (which Stream D produces; this command can shell out with a clear error if the module isn't available).

**Signals:** SIGINT → checkpoint + clean exit (exit code 130). Validation error → exit 1 + Pydantic error to stderr. Runtime error → exit 2.

**Acceptance tests:**

1. `nagme run --config fixtures/tiny_run.yaml` completes 10 iterations and writes `grid.json` to output_dir.
2. Invalid YAML → exit 1, Pydantic error to stderr.
3. Resume from checkpoint continues the iteration count from where it left off.
4. SIGINT mid-run triggers a checkpoint write before exit.
5. `nagme stats` prints a 4-line summary: num_elites / coverage / qd_score / top-k fitness.
6. Missing `nagme.archive_bridge` → `nagme bridge-archive` prints a clear error (not a bare traceback) and exits 1.

**Commit:**

```
feat(cli): add nagme CLI with run/eval/stats/bridge-archive subcommands
```

---

## Stream B — LM-layer integration tests (Independent)

**Branch:** `stream-b-lm-tests`
**Depends on:** nothing. Pure test additions. Runs fully in parallel with Stream A.

**Scope:** Close test-coverage gap on `nagme/integrations/dspy_*` and `lm_*` modules. No production code changes.

**Files (all new):**
- `tests/fixtures/__init__.py`
- `tests/fixtures/fake_lm.py` — `FakeLM` class, ~60 LOC.
- `tests/test_dspy_mutator.py` — ~100 LOC.
- `tests/test_dspy_seeder.py` — ~80 LOC.
- `tests/test_dspy_behavior_discovery.py` — ~100 LOC.
- `tests/test_lm_budget.py` — ~60 LOC.
- `tests/test_lm_config.py` — ~40 LOC.
- `tests/test_longcot_loader.py` — ~40 LOC.

**FakeLM fixture (`tests/fixtures/fake_lm.py`):**

```python
from __future__ import annotations

import json
from typing import Any


class FakeLM:
    """Deterministic stand-in for a DSPy LM.

    Accepts a list of responses (strings or Exception instances). Calls pop
    off the front; subsequent calls reuse the last response. Exceptions
    re-raise on call to let callers test failure paths.
    """

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.call_log: list[dict[str, Any]] = []

    def __call__(self, prompt: str = "", **kwargs) -> list[str]:
        self.call_log.append({"prompt": prompt, "kwargs": kwargs})
        if not self._responses:
            return [""]
        response = self._responses[0] if len(self._responses) == 1 else self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return [response]

    # DSPy protocol stubs — extend as needed
    def basic_request(self, prompt: str, **kwargs) -> dict:
        return {"choices": [{"text": self(prompt, **kwargs)[0]}]}
```

**Test strategy per module:**

- **`dspy_mutator`** — `test_mutate_returns_valid_genome_on_lm_success`, `test_mutate_falls_back_on_lm_json_error`, `test_mutate_respects_budget_exhaustion`.
- **`dspy_seeder`** — `test_seeder_parses_candidate_list_from_lm_output`, `test_seeder_rejects_malformed_candidates`, `test_seeder_returns_empty_on_all_rejected`.
- **`dspy_behavior_discovery`** — `test_discovers_behavior_dims_from_rlm_output`, `test_falls_back_to_default_dims_on_parse_failure`.
- **`lm_budget`** — `test_budget_blocks_after_max_calls`, `test_budget_restore_on_release`, `test_budget_thread_safe` (use threading + lock).
- **`lm_config`** — `test_from_env`, `test_from_yaml`, `test_validation_errors_surface`.
- **`longcot_loader`** — `test_load_and_roundtrip`, `test_reject_malformed_scaffold`.

**Acceptance:** all 6 test files pass; ~20-25 new tests total; no real LM calls in any test (grep for `import dspy` guards + skip if unreachable, or use the FakeLM).

**Commit convention per file:**

```
test(integrations): add FakeLM fixture + dspy_mutator tests
```

Six separate commits OK (one per test file + one for fixture). Or one bundled commit is also fine.

---

## Non-goals (all streams)

- **Do NOT** touch files outside your stream's file-scope list. Cross-stream merges happen in the main branch, not inside worker branches.
- **Do NOT** modify `nagme/core.py`, `nagme/mapelites.py` (except P1.1's `Searcher` kwarg), `nagme/evaluators/*`, `nagme/router/*`, or any `nag_mapelites_qd*.py`.
- **Do NOT** add benchmark suites, examples, docs, or CI — those belong to Plan C.
- **Do NOT** push or merge — that's the orchestrator's job post-orchestrate.

## Global rules (all streams)

1. **TDD:** write failing test → make it pass → commit. One commit per logical unit.
2. **Commit format:** conventional prefix (feat/fix/test/docs/chore) + short scope + 1-line summary + `Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>` trailer.
3. **Test before commit:** `PYTHONIOENCODING=utf-8 py -m pytest tests/ -q` must pass end-to-end before every commit. If it doesn't, fix the regression before committing.
4. **No branch-push, no merge.** Stay on your worktree branch; exit cleanly.
5. **Final action:** `git log --oneline | head -5` to stdout before exit so orchestrate records commits in pane output.

---

## Post-stream consolidation (main session)

After Streams A and B land and merge:
- Final test count target: 225 (P0) + ~30 (P1.1) + ~10 (P1.2) + ~25 (P1.3) = **~290 passing**.
- Bump `__version__` to `0.1.0-p1`.
- Tag `v0.1.0-p1` locally.

## What's next

Plan C (P2) — legacy cleanup, archive bridge, examples, docs, CI — runs in parallel with this plan via the same orchestrate dispatch. See `IMPLEMENTATION_PLAN_LIBRARY_P2.md`.
