# NAGME v0.1 — P2 Release Polish Implementation Plan

> **For agentic workers:** This plan is split into 5 streams designed for parallel execution via `psmux orchestrate`. Streams C, D, E are independent. Streams F and G depend on Stream A (from Plan B / P1) landing first — the orchestrator handles this via `depends_on`.

**Goal:** Ship v0.1 by cleaning legacy layout, bridging the two archive formats, expanding examples, building docs, and wiring CI.

**Tech Stack:** Python 3.10+, pytest, mkdocs-material, GitHub Actions. No new runtime deps.

**Baseline:** 225 tests passing as of commit `ffe5191`. After Plan B lands, baseline rises to ~290. P2's own streams add another ~15 tests (archive bridge + expanded examples that include smoke assertions).

---

## Stream C — Legacy cleanup (Independent)

**Branch:** `stream-c-legacy`
**Depends on:** nothing.

**Scope:** Move the frozen legacy scripts into a `legacy/` subfolder to clarify they're reproduction artifacts, not public API. Update imports so tests still pass.

**Files:**
- `git mv nag_mapelites_qd.py legacy/nag_mapelites_qd.py`
- `git mv nag_mapelites_qd_main.py legacy/nag_mapelites_qd_main.py`
- `git mv nag_mapelites_qd_part2.py legacy/nag_mapelites_qd_part2.py`
- `git mv NAG_MEQD_Complete_SelfContained.ipynb legacy/NAG_MEQD_Complete_SelfContained.ipynb`
- Create: `legacy/__init__.py` (empty).
- Create: `legacy/README.md` — frozen-by-policy doc, ~30 lines.
- Modify: `tests/conftest.py` — update path setup from `repo_root` to `repo_root / "legacy"`.
- Modify: `nagme/integrations/nagme_native.py` — update imports from `nag_mapelites_qd` to `legacy.nag_mapelites_qd`.
- Modify: `README.md` — update the File Structure section to reflect `legacy/` dir.

**`legacy/README.md` content:**

```markdown
# Legacy Scripts (Frozen)

These files reproduce the original preprint experiments. They are NOT part
of the public `nagme` library API. Do not depend on them from new code.

- `nag_mapelites_qd.py` — architecture specs, cells, operations (incl. P1.1
  AdaptiveChannelLayer fix).
- `nag_mapelites_qd_part2.py` — evaluator, mutator, MAP-Elites loop.
- `nag_mapelites_qd_main.py` — pipeline orchestration + baselines.
- `NAG_MEQD_Complete_SelfContained.ipynb` — single-file Colab notebook.

The modern library lives in `nagme/`. Legacy integration is wrapped by
`nagme/integrations/nagme_native.py`.
```

**conftest.py update:**

```python
# before
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# after
_REPO_ROOT = Path(__file__).resolve().parent.parent
_LEGACY = _REPO_ROOT / "legacy"
if str(_LEGACY) not in sys.path:
    sys.path.insert(0, str(_LEGACY))
# Keep repo root on path too (for nagme.*)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
```

**Acceptance:**
- `PYTHONIOENCODING=utf-8 py -m pytest tests/ -q` still returns ~225 passing (or whatever the baseline is at time of execution — no regression).
- `tests/test_smoke_legacy.py` still imports legacy classes successfully.
- `from nagme.integrations.nagme_native import *` still works.
- `ls legacy/` shows 4 files + `README.md` + `__init__.py`.

**Commit:**
```
refactor(legacy): move nag_mapelites_qd*.py into legacy/ subfolder
```

Single commit. Use `git mv` (preserves blame history).

---

## Stream D — Archive format bridge (Independent)

**Branch:** `stream-d-archive-bridge`
**Depends on:** nothing.

**Scope:** Provide a converter between the two archive formats (`nagme.mapelites.Grid` dense JSON ↔ `nagme.router.SparseArchiveGrid` SQLite). Needed for Phase F transfer studies.

**Files:**
- Create: `nagme/archive_bridge.py` — ~80 LOC.
- Create: `tests/test_archive_bridge.py` — ~80 LOC.
- Modify: `nagme/__init__.py` — add `grid_to_sparse`, `sparse_to_grid` to exports.

**`archive_bridge.py` public API:**

```python
from pathlib import Path
from typing import Callable

from nagme.core import Genome, BehaviorFn
from nagme.mapelites import Grid, Elite
from nagme.router.archive import SparseArchiveGrid


def grid_to_sparse(
    grid: Grid,
    cell_key_fn: Callable[[Elite], str],
    out_path: Path,
) -> SparseArchiveGrid:
    """Convert dense continuous Grid to sparse categorical SparseArchiveGrid.

    cell_key_fn maps each Elite to a categorical cell key; caller chooses
    the bucketization (e.g. bucket_latency + bucket_cost + bucket_context).
    Pareto dominance in the target archive is applied per the archive's rule.
    Returns the new archive; also persists to out_path via SQLite.
    """


def sparse_to_grid(
    archive: SparseArchiveGrid,
    genome_cls: type[Genome],
    behavior_fn: BehaviorFn,
    behavior_bounds: list[tuple[float, float]],
    resolution: int = 10,
) -> Grid:
    """Convert sparse archive back to dense grid for viz/QD metrics.

    Runs behavior_fn over each stored genome to recover continuous
    descriptors; discretizes per the given bounds+resolution.
    """
```

**Acceptance tests:**
1. Round-trip: `grid → sparse → grid` preserves elite count.
2. Best-fitness preservation: for each sparse cell, the elite with max fitness among its contributors is what the original grid had.
3. Cell-key collisions: when multiple elites map to the same sparse cell, target archive's Pareto rule is applied correctly (use `nagme.router.archive`'s default).
4. `sparse_to_grid` with empty archive returns an empty grid (not raise).

**Commit:**
```
feat(archive): add grid<->sparse bridge for Phase F transfer studies
```

---

## Stream E — CI workflow (Independent)

**Branch:** `stream-e-ci`
**Depends on:** nothing.

**Scope:** GitHub Actions workflow for test + lint + wheel build. No secrets, no publishing — that's a manual step until v0.2.

**Files (new):**
- `.github/workflows/ci.yml` — ~70 LOC.

**Workflow content:**

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    strategy:
      fail-fast: false
      matrix:
        python-version: ["3.10", "3.11", "3.12"]
        os: [ubuntu-latest, windows-latest]
    runs-on: ${{ matrix.os }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      - name: Install
        run: |
          python -m pip install --upgrade pip
          pip install -e ".[dev]"
      - name: Ruff lint
        run: ruff check nagme/
      - name: Ruff format check
        run: ruff format --check nagme/
      - name: Pytest
        run: pytest tests/ -q

  build:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install build
      - run: python -m build
      - uses: actions/upload-artifact@v4
        with:
          name: dist
          path: dist/
```

**Acceptance:**
- File exists at `.github/workflows/ci.yml`.
- YAML validates (no syntax errors).
- No other changes in this stream.

**Commit:**
```
ci: add GitHub Actions workflow for test + lint + wheel build
```

---

## Stream F — Examples (Depends on Stream A)

**Branch:** `stream-f-examples`
**Depends on:** `stream-a-runners-cli` (needs runners + CLI to demo against).

**Scope:** Expand `examples/` from 1 file to 4, plus an examples README.

**Files (new/modified):**
- Modify: `examples/openmythos_search.py` — update to use P0 `Evaluator` API if not already.
- Create: `examples/nb201_cached_demo.py` — ~80 LOC.
- Create: `examples/router_hello_bridllm.py` — ~60 LOC.
- Create: `examples/dspy_seeded_demo.py` — ~100 LOC.
- Create: `examples/cli_demo.yaml` — config used by CLI demo.
- Create: `examples/README.md` — ~50 lines.
- Modify: `.gitignore` — add `examples/output/` if not present.

**Per-example contract:**
- Runs end-to-end in under 60s on CPU.
- Imports only `nagme.*` + stdlib (no repo-local helpers).
- Prints QD stats (coverage, qd_score, top-1 fitness) on exit.
- Writes any output to `examples/output/<name>/` (gitignored).

**Examples README structure:**

```markdown
# NAGME Examples

| Example | What it shows | Runtime |
|---|---|---|
| `openmythos_search.py` | Full OpenMythos search with MythosMutator + SpectralProxyFitness | ~30s (CPU stub) |
| `nb201_cached_demo.py` | 500-iter MAP-Elites on NB201 via CachedFitness.from_nb201 | ~15s |
| `router_hello_bridllm.py` | Toy 3-paradigm router via SparseArchiveGrid + record_outcome | ~5s |
| `dspy_seeded_demo.py` | DSPy-seeded archive bootstrap + SyntheticFitness iteration | ~45s |

Each example prints final QD stats and writes artifacts to
`examples/output/<name>/`. Outputs are gitignored.
```

**Acceptance:**
- All 4 examples run to completion with `py examples/<name>.py` on CPU.
- No import errors, no unhandled exceptions.
- Final-line output contains expected QD stat keys.

**Commit (one per example + one for README is fine):**
```
feat(examples): add NB201 cached demo
feat(examples): add router bridLLM hello-world
feat(examples): add DSPy-seeded bootstrap demo
docs(examples): add examples README
```

---

## Stream G — Docs site (Depends on Streams A + D)

**Branch:** `stream-g-docs`
**Depends on:** `stream-a-runners-cli` (needs runners/CLI in API docs), `stream-d-archive-bridge` (needs archive_bridge in API docs).

**Scope:** Build a minimum-viable mkdocs-material site. Don't aim for perfect; aim for "a reader can orient + find API."

**Files (new):**
- `mkdocs.yml` — ~30 LOC.
- `docs/index.md` — landing, 1-min pitch, install.
- `docs/getting-started.md` — 5-minute NB201 walkthrough.
- `docs/concepts/evaluators.md`
- `docs/concepts/grids-dense-vs-sparse.md`
- `docs/concepts/runners.md`
- `docs/api/core.md` — `::: nagme.core` (mkdocstrings auto-generates).
- `docs/api/mapelites.md`
- `docs/api/router.md`
- `docs/api/evaluators.md`
- `docs/api/runners.md`
- `docs/api/archive_bridge.md`
- Modify: `pyproject.toml` — add `mkdocs-material`, `mkdocstrings[python]` to `[project.optional-dependencies].docs`.

**`mkdocs.yml` skeleton:**

```yaml
site_name: NAGME
site_description: MAP-Elites quality-diversity for neural architecture search
repo_url: https://github.com/Nozomi1856/Neural-Architecture-Generation-using-MAP-Elites-Quality-Diversity
theme:
  name: material
  features:
    - navigation.tabs
    - content.code.copy
plugins:
  - search
  - mkdocstrings:
      default_handler: python
nav:
  - Home: index.md
  - Getting Started: getting-started.md
  - Concepts:
      - Evaluators: concepts/evaluators.md
      - Grids: concepts/grids-dense-vs-sparse.md
      - Runners: concepts/runners.md
  - API:
      - core: api/core.md
      - mapelites: api/mapelites.md
      - router: api/router.md
      - evaluators: api/evaluators.md
      - runners: api/runners.md
      - archive_bridge: api/archive_bridge.md
markdown_extensions:
  - admonition
  - pymdownx.highlight
  - pymdownx.superfences
```

**`docs/index.md` content (example):**

```markdown
# NAGME

MAP-Elites quality-diversity library for **neural architecture search**.

## Install

    pip install nagme

## Why MAP-Elites?

NAGME maintains an archive of diverse high-performing architectures rather
than converging on a single best. Each elite occupies a cell in a behavior
space you define; mutation + cached/proxy fitness drive exploration.

## In 60 seconds

    from nagme import Grid, Searcher, EvaluatorContext
    from nagme.evaluators import SyntheticFitness
    # ... (continued in Getting Started)
```

**Acceptance:**
- `mkdocs build --strict` exits 0 (no warnings, no broken links).
- `mkdocs serve` renders at http://127.0.0.1:8000 without traceback.
- Every API page renders the module's docstring + public symbols.

**Commit:**
```
docs(site): add mkdocs-material site with concepts + API reference
```

---

## Non-goals (all streams)

- **Do NOT** touch files outside your stream's file-scope list.
- **Do NOT** modify `nagme/core.py`, `nagme/mapelites.py`, `nagme/evaluators/*`, `nagme/router/*` except where your stream explicitly says so.
- **Do NOT** merge, push, or tag.

## Global rules (all streams)

1. Tests must still pass after every commit: `PYTHONIOENCODING=utf-8 py -m pytest tests/ -q`.
2. Conventional commit prefix + `Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>` trailer.
3. Stream F and G: verify by running the actual example scripts / `mkdocs build --strict`, not just by file existence.
4. Final action: `git log --oneline | head -5` to stdout before exit.

---

## Post-stream consolidation (main session)

After all 7 streams (A, B from Plan B + C, D, E, F, G from this plan) land:
- Merge order: B, C, D, E → main (parallel-safe, minimal conflict surface). Then A → main. Then F, G → main.
- Expected test count: 225 (P0) + ~30 (A P1.1) + ~10 (A P1.2) + ~25 (B) + 0 (C, just moves) + ~10 (D) + 0 (E) + ~5 (F smoke) + 0 (G) = **~305 passing**.
- Bump `__version__` to `0.1.0` (full release).
- Tag `v0.1.0` locally.

## What's next (post-v0.1)

- P3 benchmark suite (deferred until after workshop paper lands).
- PyPI publish (manual, after local sanity check).
- Phase F downstream integration with bridLLM (see `IMPLEMENTATION_PLAN_PHASE_F.md`).
