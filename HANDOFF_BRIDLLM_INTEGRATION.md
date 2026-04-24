# HANDOFF — NAGME × bridLLM router integration

**Mirror of:** `D:/Home/bridLLM/HANDOFF_NAGME_ROUTER.md`
**Authoritative plan:** `IMPLEMENTATION_PLAN_PHASE_F.md` (this repo)
**Design source:** `D:/Home/bridLLM/DESIGN_MAPELITES_ROUTER.md`
**Date:** 2026-04-22

---

## One-paragraph context

bridLLM's cascade router (`app/cascade_router._compound_path`) is a
hand-tuned 11-stage paradigm router that matches 97% of Opus 4.6
quality at ~$0/query. bridLLM has already written a design document
(`DESIGN_MAPELITES_ROUTER.md`) proposing to reframe this cascade as a
MAP-Elites archive retrieval, citing NAGME as the upstream source for
`SparseArchiveGrid`. NAGME provides the QD engine + RLM-discovered
behavior-space prompt. We execute both sides of this integration
together over 4–6 weeks, riding bridLLM's already-budgeted GEPA-500
run for seed rollouts.

---

## Who owns what

| Component | Owner | Location |
|---|---|---|
| `SparseArchiveGrid` + `ResultsTracker` | NAGME | `nagme/router/archive.py` |
| `BehaviorVector`, `RouterConfig` schemas | NAGME | `nagme/router/behavior.py` |
| Behavior-vector computation at request time | bridLLM | `app/router_archive.py` (wraps NAGME) |
| Fitness tuple emission | bridLLM | `app/reward_llm.py` + `app/reward_modal.py` |
| Archive read/write in `_compound_path` | bridLLM | `app/cascade_router.py` |
| GEPA-500 dual-write harvester | bridLLM | `scripts/harvest_distillation.py` |
| Shadow-mode / A/B eval harness | bridLLM | `eval/archive_vs_cascade.py` |
| Transfer study (E2) | NAGME | `experiments/run_transfer_study.py` |
| Zero-shot new-paradigm (E3) | NAGME | `experiments/run_zero_shot_paradigm.py` |
| Workshop paper draft | NAGME | `PUBLICATION.md` update |

---

## Import pattern (bridLLM side)

```python
# pip install -e D:/Home/NAGME/...   (or via pyproject dep)
from nagme.router.archive import SparseArchiveGrid, ResultsTracker
from nagme.router.behavior import BehaviorVector, RouterConfig

archive = SparseArchiveGrid(path="~/.nagme/archives/bridllm.sqlite")
# ...compute bv from query...
elite = archive.get_elite(bv)
if elite is not None:
    config = elite.config
else:
    config = fallback_cascade(query)  # cold start
```

---

## Phase dependencies (short form)

- **Phase 0** (NAGME) extracts archive + schema → gates GEPA-500 launch
- **Phase 1** (bridLLM) runs GEPA-500 with dual-write → 60K rollouts
- **Phase 2** (NAGME) finishes preprint arc in parallel
- **Phase 3** (bridLLM) integrates archive into `_compound_path` (shadow)
- **Phase 4** (bridLLM) runs production A/B → workshop-minimum claim
- **Phase 5** (NAGME) transfer study on academic benchmarks
- **Phase 6** (NAGME) zero-shot new-paradigm cell-filling
- **Phase 7** (NAGME) workshop paper + blog

Full details in `IMPLEMENTATION_PLAN_PHASE_F.md`.

---

## Rollback protocol

Any side can disable the integration independently:

- **Disable archive write:** set `NAGME_ARCHIVE_ENABLED=0` in bridLLM
  env. GEPA-500 proceeds normally, only `DistillationStore` is fed.
- **Disable archive read:** set `ARCHIVE_DISPATCH_PCT=0`. Cascade
  dispatches 100% of traffic, archive is a shadow-only observer.
- **Remove NAGME dependency entirely:** revert bridLLM's
  `app/router_archive.py` to a no-op stub; `nagme` import removed.
  Per-query cost: zero net overhead from integration.

No phase of the integration is load-bearing for either project's
existing work. bridLLM's cascade continues to work without NAGME.
NAGME's preprint continues to work without bridLLM.

---

## Current state checklist (update as phases land)

- [x] Phase 0.1 — `nagme/router/archive.py` written, `SparseArchiveGrid` + `ResultsTracker` + `Elite` public (2026-04-22)
- [x] Phase 0.2 — `nagme/router/behavior.py` schema frozen (categorical BehaviorVector + RouterConfig + FitnessTuple, no pydantic dep)
- [x] Phase 0.3 — `tests/test_router_archive.py` + `test_router_behavior.py` green — **170 passed** (baseline 121 + 49 new)
- [x] Phase 0.4 — Import-compat verified from external venv: `from nagme.router.archive import SparseArchiveGrid` works
- [ ] Phase 0.5 — bridLLM Phase 4 harvester dual-writes to archive (**bridLLM-side, not started**)
- [ ] Phase 0.6 — gate passed; GEPA-500 cleared to launch
- [ ] Phase 1 — GEPA-500 completes; ≥ 50K rows in archive
- [ ] Phase 3.6 — shadow mode shows ≥ 0.9 rank correlation
- [ ] Phase 4 gate — G4 passed (≥ 4.5 judge, ≥ 30% P50 reduction)
- [ ] Phase 5 gate — G5 passed (archive Pareto-dominates ≥ 2/3 families)
- [ ] Phase 6 gate — G6 passed (zero-shot placement ≥ 70%)
- [ ] Phase 7 — workshop draft submitted
