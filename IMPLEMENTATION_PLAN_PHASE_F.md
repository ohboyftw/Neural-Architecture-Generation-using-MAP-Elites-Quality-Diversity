# Implementation Plan — Phase F: NAGME × bridLLM Paradigm Router

**Status:** ready, scheduled after NAGME Phase A–E and bridLLM GEPA-500 launch prep
**Date:** 2026-04-22
**Owner:** solo (Aravind)
**Read first:** `HANDOFF.md`, `IMPLEMENTATION_PLAN.md` (Phase A), `D:/Home/bridLLM/DESIGN_MAPELITES_ROUTER.md`, `D:/Home/bridLLM/ARCHITECTURE_REVIEW_2026-04-17.md`

---

## 0. The 90-second context

NAGME (QD-NAS engine, preprint arc) and bridLLM (production hybrid-LLM
router, 97% of Opus 4.6 quality at ~$0/query) are adjacent enough that
bridLLM has already written `DESIGN_MAPELITES_ROUTER.md` citing NAGME as
the upstream source for its next-gen cascade. We are going to land both
sides of that integration.

**Thesis:** test-time compute paradigms don't need to be hand-picked —
they can be **discovered** by QD. A NAGME archive seeded from bridLLM's
GEPA-500 rollouts routes production traffic at least as well as
bridLLM's hand-tuned 11-stage `_compound_path`, at ≥30% lower P50
latency, **and transfers zero-shot to academic benchmarks on
long-context, math, and multi-hop QA.**

**What makes this shippable now:** GEPA-500 is about to launch (~12h
wall, 60K rollouts at ~$0 marginal). If NAGME's archive module exists
before launch, every rollout writes into it — the seed archive is free.
If we miss that window, we reconstruct post-hoc from checkpoints, which
is noisier.

**Budget cap: $100 marginal** above what bridLLM GEPA-500 and NAGME
Phase A–E already spend. Hard.

---

## 1. Goals (in priority order)

1. **G1 — Archive module extracted from NAGME and usable by bridLLM**
   (`nagme.router.archive`) before GEPA-500 launches. Installs as a
   regular Python dependency; no circular imports; typed behavior
   vector schema aligned with `DESIGN_MAPELITES_ROUTER.md`.
2. **G2 — GEPA-500 rollouts stream into the archive.** Every call to
   `nemotron_metric` writes `(behavior_vector, config, score, latency,
   cost)` to a single NAGME archive under bridLLM's workspace. Read
   path is off (shadow mode) — archive accumulates without influencing
   dispatch.
3. **G3 — Shadow-mode A/B: archive proposals tracked alongside cascade
   decisions for held-out bridLLM traffic.** No production behavior
   change. Goal: demonstrate archive dispatch ≥0.9 rank-correlation
   with cascade dispatch on overlapping cells (sanity that archive
   converges to what the hand-tuned logic found).
4. **G4 — Primary-path A/B: archive dispatches 10% of production,
   cascade 90%.** Compare held-out judge score + P50 latency on
   matched cells. Gate (from `DESIGN_MAPELITES_ROUTER.md`): held-out
   judge ≥ 4.5 at ≥30% lower P50 latency.
5. **G5 — Transfer study (E2):** frozen archive evaluated on academic
   benchmarks (oolong, GSM8K/MATH-500, HotpotQA/MuSiQue). Gate: archive
   Pareto-dominates best fixed paradigm on ≥2/3 families.
6. **G6 — Zero-shot new-paradigm study (E3):** add λ-RLM long-context
   scaffold as a paradigm the archive wasn't trained on; measure
   whether the archive places it in sensible cells without retraining.
   Gate: new paradigm placed correctly on ≥70% of relevant cells.
7. **G7 — Workshop-paper draft** with three result figures: (1)
   bridLLM production A/B, (2) E2 transfer heatmap, (3) E3 zero-shot
   cell-filling.

## 2. Non-goals (cut if you find yourself doing these)

- ❌ Redesigning the behavior-vector schema once bridLLM is consuming
  it. Schema is frozen at Phase 0; later axes get added as optional
  dimensions with default `None`.
- ❌ Re-implementing GEPA, the DSPy integration, or any bridLLM
  internals. We consume bridLLM's outputs, we don't modify its
  optimizer.
- ❌ Running Phase F experiments on Claude / GPT. The Coding Plan gives
  enough Qwen headroom for everything; frontier API calls are
  optional and postponed to the writing phase if they're warranted.
- ❌ Writing a full conference paper before the production A/B shows a
  result. Workshop draft first; conference scale-up only if G4 and
  G5 both pass.
- ❌ Touching NAGME's current `IMPLEMENTATION_PLAN.md` (Phase A).
  Phase A must finish its own arc first. Phase F slots after.

---

## 3. Cycle coupling — the critical scheduling constraint

Phase F cannot derail either project's in-flight work:

### bridLLM cycle (leads; Phase F rides on GEPA-500)

- **4 pre-GEPA-500 tasks** (~4.5–5h eng): Phase 2 (CoT bonus in
  `nemotron_metric`), Phase 4 (harvest_distillation + DistillationStore
  wiring), Phase 3 (staged optimizer), Phase 1C (multi-turn metric).
- **GEPA-500 run** (~12h wall, ~60K rollouts).
- **Post-run:** r17 Mem0, r12 Math PRM, `_compound_path` extraction,
  file-size cleanup, and the MAP-Elites router integration from
  `DESIGN_MAPELITES_ROUTER.md` (~4–5 days eng).

### NAGME cycle (runs in parallel to bridLLM wall-clock where possible)

- **IMPLEMENTATION_PLAN review edits** applied (~30 min) — blocks
  Phase A.
- **Phase A (A1–A5, tasks #32–#37):** ~3–4h focused work; can run
  serially during GEPA-500's 12h wall without conflict.
- **Phase B–E (tasks #38–#51):** after Phase A; pre-flight before
  C5 (Modal, $25 cap); delivers preprint evidence.

### Phase F scheduling

Phase F's engineering interleaves with both cycles such that:
- **Phase 0 (foundation, ~6h eng)** happens in the same week as
  bridLLM's pre-GEPA-500 tasks. Phase 0.6 **modifies** bridLLM's
  Phase 4 harvester to dual-write; everything else is NAGME-side and
  independent.
- **Phase 1 (GEPA-500 runs; ~12h wall, ~0h eng)** parallelizes with
  NAGME IMPLEMENTATION_PLAN review edits + Phase A execution.
- **Phase 2 (NAGME preprint Phase B–E)** runs after Phase A, in
  parallel with bridLLM's post-GEPA-500 priorities.
- **Phase 3 (bridLLM MAP-Elites router integration)** is serialized —
  developer attention is on bridLLM code. NAGME preprint writing can
  be interleaved lightly.
- **Phase 4 (production A/B)** is production time, low touch.
- **Phases 5–7 (transfer / zero-shot / writing)** are NAGME-side
  again.

Worst-case wall-time from today to workshop submission: **~6 weeks**.
Best-case if GEPA-500 lands on its first run: **~4 weeks**.

---

## 4. Success criteria — three tiers

| Tier | Claim | Evidence required | Venue |
|---|---|---|---|
| **Minimum (workshop)** | QD-discovered archive matches bridLLM hand-tuned cascade on production held-out at 30% lower P50 | G4 passes | GECCO / AutoML workshop |
| **Strong (short paper)** | Same archive Pareto-dominates best fixed paradigm on ≥2/3 academic benchmark families | G4 + G5 pass | ICLR / NeurIPS short paper |
| **Disruptive (spotlight)** | Same archive generalizes zero-shot to a new paradigm not in training | G4 + G5 + G6 pass | Spotlight + blog virality likely |

Each tier is independently falsifiable. If G4 fails, the paper
pivots to "QD router struggles to match hand-tuned production
cascade — here's why" (still publishable as a methods note). If G5
fails but G4 passes, we have a production win without a
generalization story — workshop-caliber. If all three pass, thesis
material.

---

## 5. Phase 0 — Foundation (week 1, ~6h eng)

**Goal:** unlock G1 before GEPA-500 launches.

### 5.1 Extract `SparseArchiveGrid` from `nag_mapelites_qd_part2.py`
- **What:** lift `SparseArchiveGrid` + `ResultsTracker` into a new
  module `nagme/router/archive.py`.
- **Strip:** CIFAR-specific fields, legacy serialization quirks.
- **Keep:** typed add/top_k/project-to-cell API; SQLite persistence
  option (new — GEPA-500 writes 60K rows; in-memory is fine but
  SQLite makes post-hoc analysis trivial).
- **Tests:** `tests/test_router_archive.py` — round-trip a 1000-row
  archive through write/read/top-k/persistence. 5 tests min.
- **Effort:** 2h.
- **Rollback:** module is additive; if broken, delete + revert tests.

### 5.2 Behavior-vector schema
- **What:** `nagme/router/behavior.py` — pydantic models for the
  behavior vector, matching `DESIGN_MAPELITES_ROUTER.md` spec:

  ```python
  class BehaviorVector(BaseModel):
      latency_bucket: Literal["<1s", "1-5s", "5-20s", ">20s"]
      cost_bucket: Literal["<0.001", "0.001-0.01", ">0.01"]  # USD
      task_type: Literal["trivial", "general", "reasoning", "code_fast", "code_deep"]
      context_size: Literal["<1k", "1-8k", "8-32k", "32-128k", ">128k"]
      tool_usage: Literal["none", "web", "code_exec", "both"]

  class RouterConfig(BaseModel):
      model: str
      num_predict: int
      bestofn_n: int
      verify_gate: Literal["none", "groq_mini", "cascade"]
      paradigm: str  # "direct", "cot", "tot", "sc", "bon", "lambda_rlm", ...
      extras: dict[str, Any] = {}  # future axes — e.g. adaptive_n, refine_threshold
  ```
- **Principle:** additive-only. Adding a new axis never breaks an
  existing archive; old rows get `None` for new fields.
- **Effort:** 1h.
- **Rollback:** same as 5.1.

### 5.3 Tests + local smoke
- `tests/test_router_archive.py` — as above.
- `tests/test_router_behavior.py` — schema validation, serialization
  round-trip, default-fill semantics.
- Local smoke: write 100 synthetic rows, read top-k per cell, verify
  cell occupancy histogram is sensible.
- **Effort:** 1h.

### 5.4 Cross-repo HANDOFF note
- **What:** create `D:/Home/bridLLM/HANDOFF_NAGME_ROUTER.md` + mirror
  into `D:/Home/NAGME/.../HANDOFF_BRIDLLM_INTEGRATION.md`.
- **Contents:** (a) one-paragraph context, (b) schema summary, (c)
  import pattern (`from nagme.router.archive import SparseArchiveGrid`),
  (d) phase dependencies + rollback protocol, (e) who owns what.
- **Effort:** 0.5h.

### 5.5 bridLLM Phase 4 harvester — dual-write extension
- **Which existing bridLLM phase:** Phase 4 (`scripts/harvest_distillation.py`).
- **Original plan:** harvest rollouts + write to `DistillationStore`.
- **Phase F extension:** same harvester also writes each rollout as a
  row into the NAGME archive keyed on the computed behavior vector.
- **Where:** the harvester already runs inside the GEPA training loop
  via a callback on `nemotron_metric`. We add a second write path.
- **Effort:** +0.5h (most work is in the shared schema module we've
  already written in 5.2).
- **Rollback:** dual-write is behind a flag `NAGME_ARCHIVE_ENABLED`
  (default on during Phase F, default off if we need to disable).
  Store write is load-bearing; archive write is best-effort (try/except,
  log on error, do not fail the GEPA step).

### 5.6 Phase 0 gate — ALL must pass before GEPA-500 launches

- [ ] `pytest tests/test_router_archive.py tests/test_router_behavior.py` green (NAGME)
- [ ] `nagme.router.archive` importable from bridLLM venv (`py -c "from nagme.router.archive import SparseArchiveGrid"` returns cleanly)
- [ ] bridLLM Phase 4 harvester smoke-tested on a 10-item GEPA run — archive has 10 rows
- [ ] Behavior-vector schema written, tested, and referenced from both `DESIGN_MAPELITES_ROUTER.md` and the NAGME HANDOFF
- [ ] bridLLM Phases 2, 3, 1C complete (their own gates, not Phase F's)

If all gates pass → GEPA-500 cleared to launch.

---

## 6. Phase 1 — GEPA-500 runs (week 1–2, ~12h wall, ~0h eng)

**What:** the launch is entirely bridLLM's operation, per the existing
plan:

```powershell
py scripts/optimize_gepa.py --pipeline bestofn \
   --trainset-500 data/gepa_trainset_500.json \
   --staged --max-wall-hours 12 --harvest --multi-turn
```

**Phase F side:** nothing. The dual-write from Phase 0 streams rollouts
into the archive. We don't touch the run.

### 6.1 Parallel NAGME work during the 12h wall

The developer monitors GEPA via the `b2xnmfgu2` trigger. Idle
developer time is best spent executing NAGME's Phase A:

- **6.1.1** Apply NAGME's 9 pending IMPLEMENTATION_PLAN review edits
  (~30 min) — see `project_next_steps.md` memory.
- **6.1.2** Execute NAGME Phase A (A1–A5, tasks #32–#37) serially
  in main session (~3–4h).

These are **NAGME-side only, do not touch bridLLM**. If GEPA-500 fails
mid-run, NAGME work is unaffected and we restart GEPA.

### 6.2 Phase 1 gate

- [ ] GEPA-500 completes with held-out judge score ≥ **4.42** (gate v3
  baseline from 2026-04-19 checkpoint). ≥ **4.5** is the stretch
  target for G4.
- [ ] Archive has ≥ 50K rows across ≥ 30 populated cells
  (reality-check on seed quality)
- [ ] NAGME tests remain 121/121 passing
- [ ] NAGME Phase A complete (A1–A5 all green, task list updated)

### 6.3 Fallback — if GEPA-500 fails

- If fails in < 4h wall: diagnose, relaunch, no Phase F delay.
- If fails in 4–10h: if checkpoint exists, resume from latest stage;
  rollouts already in archive are still usable for E2.
- If fails in > 10h and no useful checkpoint: Phase F proceeds on
  whatever rollouts landed. Minimum viable archive is ~10K rows.

---

## 7. Phase 2 — NAGME preprint Phase B–E (week 2–3, ~8h eng)

**Scope:** NAGME-side only. Phase F does not block on this; this
blocks on Phase 1 finishing so the developer is free.

- Tasks **#38–#51** in order, per existing `project_next_steps.md`.
- Pre-flight before C5: A6/B3 + C3 smoke runs green, `--budget-cap 25`
  set.
- C5 (Modal) run with $25 hard cap.
- Archive accumulates first hundred rollouts from bridLLM live traffic
  during this window (no effort on Phase F side; dual-write continues).

**Gate:** preprint-ready archive with E8b + equivalent results. NAGME
tests remain 121/121.

---

## 8. Phase 3 — bridLLM MAP-Elites router integration (week 3–4, ~4–5 days eng)

**Scope:** bridLLM-side only. Follows `DESIGN_MAPELITES_ROUTER.md`
verbatim. Phase F contribution is that `nagme.router.archive` already
exists (Phase 0) and the seed archive is already populated (Phase 1).

### 8.1 Port into bridLLM
- New `app/router_archive.py` wraps `nagme.router.archive.SparseArchiveGrid`
  with bridLLM-specific behavior-vector computation (context-size
  bucketing from tokenizer, tool-usage detection from query classifier
  output, task-type from `fusion_classify`).
- **Effort:** 1 day.

### 8.2 Behavior vector at query time
- In `cascade_router._compound_path`, compute the behavior vector
  up-front (before the 11-stage cascade). Extract:
  - `latency_bucket`: predicted via model/task mapping
  - `cost_bucket`: predicted from input token count × tier pricing
  - `task_type`: from `fusion_classify()`
  - `context_size`: from tokenizer token count
  - `tool_usage`: from query classifier heuristic (web intent, code
    intent)
- **Effort:** 0.5 day.

### 8.3 Wire read/write into `_compound_path`
- **Shadow mode (Phase 3):** compute archive's proposed config, log
  alongside cascade's actual decision, do **not** dispatch from archive.
- Continue writing cascade outcomes into the archive (live rollouts
  accumulate).
- **Effort:** 1 day.

### 8.4 Extend judge eval → fitness tuple
- `reward_llm` + `reward_modal` already produce scores. Add: emit a
  `FitnessTuple` = `(judge_score, p50_latency, cost_usd)` keyed to the
  `(behavior_vector, config)` pair that produced the response.
- `ResultsTracker` consumes these and updates archive elite if
  fitness Pareto-dominates the current occupant.
- **Effort:** 0.5 day.

### 8.5 Shadow-mode eval harness
- New `eval/archive_vs_cascade.py`:
  - Replay a held-out 120-query benchmark.
  - For each query, log cascade's decision + archive's shadow-proposal.
  - Report: rank correlation of proposals on overlapping cells; cells
    where archive and cascade disagree (potential wins); cells where
    archive has no elite (cold-start sink).
- **Effort:** 1 day.

### 8.6 Phase 3 gate
- [ ] Shadow mode live for ≥ 48h, ≥ 200 queries logged
- [ ] Archive proposals have ≥0.9 rank correlation with cascade
  decisions on overlapping cells (sanity: archive converges to
  hand-tuned logic)
- [ ] Disagreement cells categorized (archive proposes different config
  on ≥10% of cells — this is the pool of candidate wins for Phase 4)
- [ ] bridLLM tests still green (`pytest tests/` at 485+)

---

## 9. Phase 4 — production A/B (week 4–5, production time, low eng)

### 9.1 10% A/B
- Flag: `ARCHIVE_DISPATCH_PCT = 0.10`
- For 10% of production queries, archive dispatches (picks config
  from current cell's elite); 90% cascade dispatches as before.
- Both paths log judge score + P50 latency with the same eval harness.

### 9.2 Matched-cell comparison
- After ≥ 2 weeks of traffic or ≥ 2000 queries on each arm:
  - For cells with ≥ 50 samples on both arms, compare mean judge
    score + P50 latency.
  - Overall: held-out judge score, P50, P95, cost/query.

### 9.3 Phase 4 gate (this is G4, the workshop-minimum)
- [ ] Archive matches cascade on judge score within 0.05 absolute
  (cascade baseline: 3.70; archive must be ≥ 3.65)
- [ ] P50 latency reduction ≥ 30% on matched cells
- [ ] No regression on cost/query
- [ ] Archive dispatches > 80% of traffic without falling back to
  cascade (cold-start tax acceptable)

If gate passes → promote archive to primary dispatch, cascade as
fallback. If gate fails → diagnose, adjust behavior-vector granularity
or seed data quality, re-run. Fallback is easy because dispatch is a
flag.

---

## 10. Phase 5 — E2 transfer study (week 5, overnight, $40–80)

**Scope:** NAGME-side; archive is frozen. No bridLLM changes.

### 10.1 Academic-benchmark loaders
- New `nagme/integrations/benchmark_loaders.py`:
  - `load_oolong(bucket: Literal["8k", "64k"])` — from HuggingFace.
  - `load_gsm8k()`, `load_math500_hard()` — standard.
  - `load_hotpotqa()`, `load_musique()` — multi-hop QA.
- **Effort:** 1 day.

### 10.2 Baseline paradigms
- For each benchmark, run:
  - **Direct** (no test-time compute): 1 Qwen call
  - **CoT**: Qwen + CoT prefix
  - **Self-consistency (N=3, N=8)**: majority vote over N samples
  - **Best-of-N (N=4, N=8)**: judge-selected
  - **λ-RLM** (already unblocked via smoke_qwen.py)
  - **bridLLM cascade** (via bridLLM's own API)
  - **Archive router** (looks up cell from benchmark query's behavior
    vector, dispatches elite)

### 10.3 Measurement
- Per benchmark × paradigm cell: `(accuracy, mean_cost_tokens, p50_latency)`
- Pareto curve: quality vs cost with archive router as one point,
  each fixed paradigm as another.
- Heatmap: per-cell winner.

### 10.4 Budget
- 100 problems × 8 paradigms × 5 benchmarks ≈ 4000 calls
- Plus 100 calls for behavior-space validation on held-out
- **~5000 calls × ~3 sub-calls for BoN/SC averages ≈ 15000 calls total**
- At Coding Plan rates: **$40–60 marginal.**

### 10.5 Phase 5 gate (G5)
- [ ] Archive router Pareto-dominates the best fixed paradigm on
  ≥ 2/3 task families at matched cost, OR
- [ ] Archive router matches best fixed paradigm on all 3 with
  clean stratification by behavior cell (still publishable as
  "router generalizes without loss")

---

## 11. Phase 6 — E3 zero-shot new-paradigm (week 5–6, $10–20)

### 11.1 Add a paradigm the archive wasn't trained on
- Candidate 1: **λ-RLM long-context scaffold** wired through NAGME's
  `scaffold_search.py` (newly unblocked from earlier Qwen integration).
- Candidate 2: **Full self-consistency at N=16** (different cost
  profile from N=3/8 that was in seed data).
- Pick whichever has cleanest "cell where it should win" prediction.

### 11.2 Cell-fill evaluation
- For each cell where the new paradigm plausibly wins (high
  decomposition depth × large context, or high verification
  intensity × reasoning), run:
  - Archive's current elite (control)
  - New paradigm (treatment)
- Measure: does archive **recognize** that the new paradigm
  Pareto-dominates when you plug it in? i.e. after seeing ~20
  instances of the new paradigm, does the archive replace the elite
  in those cells?

### 11.3 Budget
- 200 queries × 2 configs × small amortization ≈ 500 calls
- **~$10–20 marginal**.

### 11.4 Phase 6 gate (G6)
- [ ] New paradigm placed correctly (replaces cell elite) on ≥ 70%
  of cells where it objectively Pareto-dominates (by blind eval), OR
- [ ] Negative result is cleanly characterized — ≤ 70% placement
  plus a concrete failure mode (e.g. "archive grid is too coarse in
  the λ-RLM-dominated regime; need one more axis").

---

## 12. Phase 7 — Writing (week 6–8, ~3 weeks calendar time)

### 12.1 Workshop draft (target: GECCO 2026 or NeurIPS AutoML workshop)
- **Figure 1** — bridLLM production A/B: judge score + P50 vs
  cascade-only over 2 weeks traffic.
- **Figure 2** — E2 transfer heatmap: paradigm × task cell,
  archive vs best fixed.
- **Figure 3** — E3 zero-shot cell-fill.
- **Methods** — composite-nudge behavior-space discovery (already
  in NAGME preprint), archive/router/elite protocol, fitness tuple.

### 12.2 Blog post hook
- One sentence: **"Test-time compute paradigms don't need to be
  hand-picked — they can be discovered. A NAGME archive seeded from
  60K GEPA rollouts routes a production hybrid-LLM system to within
  3% of Claude Opus 4.6 quality at 30% lower latency, and transfers
  zero-shot to long-context, math, and multi-hop QA."**
- Figure 1 or Figure 2 as money plot.
- CTA: `pip install nagme[router]`; docs at NAGME repo root.

### 12.3 If G4 + G5 both pass → upgrade to short-paper draft
- Target: ICLR / NeurIPS / ACL short paper.
- Add: full baseline table, ablation of behavior-vector axes,
  transfer analysis (which cells generalize, which don't).

---

## 13. Dependency graph (Gantt-ish)

```
Week 1:
  [bridLLM Phases 2, 3, 4ext, 1C] ──→ [Phase 0 NAGME extract + schema + tests]
  (parallel)                            │
                                        ↓
  ←───────────────── GATE: all Phase 0 items green ─────────────────

Week 1–2 (GEPA-500 12h wall):
  [GEPA-500 runs, archive auto-populates]
  [NAGME IMPLEMENTATION_PLAN edits]  ──→ [NAGME Phase A serial execution]
  (parallel to GEPA run)

Week 2–3:
  [NAGME Phase B–E]                  ←── GATE: preprint-ready
  [bridLLM post-GEPA cleanup: Mem0, Math PRM]
  (parallel — both NAGME-owned or bridLLM-owned)

Week 3–4 (~4–5 days focused):
  [bridLLM Phase 3: MAP-Elites router port, shadow mode]
  GATE: rank correlation ≥0.9 on shadow

Week 4–5:
  [bridLLM Phase 4: 10% A/B → promote]  GATE: G4 (judge ≥ 4.5, -30% P50)

Week 5:
  [Phase 5: E2 transfer, overnight $50]  GATE: G5

Week 5–6:
  [Phase 6: E3 zero-shot]                GATE: G6

Week 6–8:
  [Phase 7: workshop draft + blog post]
```

**Critical path:** Phase 0 must land before GEPA-500 launches.
Everything else parallelizes or serializes cleanly.

---

## 14. Rollback criteria per phase

| Phase | Failure mode | Rollback |
|---|---|---|
| 0 | `nagme.router.archive` broken, tests fail | Delete module; revert HANDOFF; bridLLM Phase 4 proceeds without archive write (DistillationStore still wired) |
| 0.6 | bridLLM dual-write crashes GEPA | Disable `NAGME_ARCHIVE_ENABLED` flag; GEPA runs normally; archive reconstructed post-hoc from checkpoints |
| 1 | GEPA-500 fails | Relaunch; NAGME Phase A unaffected; Phase F delays by whatever GEPA delays |
| 2 | NAGME Phase B–E fails | Preprint delays; Phase F unaffected (archive seed already exists) |
| 3 | bridLLM integration fails | Stay in shadow mode; diagnose; do not promote to A/B |
| 4 | A/B shows regression | Keep archive as shadow / advisor; do not promote to primary; use data to diagnose (behavior vector too coarse? seed quality?); iterate |
| 5 | E2 shows no transfer | Workshop paper pivots to "router works on distribution, doesn't generalize — here's what's missing" (still publishable) |
| 6 | E3 new-paradigm fails | Stretch goal only; doesn't affect any other phase |
| 7 | Writing stalls | Workshop deadline is soft; blog post stands alone |

---

## 15. Budget summary

| Phase | Compute cost (marginal) | Eng hours | Depends on existing budget |
|---|---|---|---|
| 0 | $0 | 6h | — |
| 1 | $0 marginal | 0h | Rides GEPA-500 (already bridLLM-budgeted) |
| 2 | $25 Modal cap (NAGME C5) | 8h | Already in NAGME plan |
| 3 | $0 | 4–5 days | — |
| 4 | $0 marginal | ~2h ops/week | Rides production traffic |
| 5 | **$40–60** | 1 day | Net new |
| 6 | **$10–20** | 0.5 day | Net new |
| 7 | $0 | ~3 weeks calendar | — |

**Total net-new marginal compute: ~$50–80** above what bridLLM and
NAGME already spend. Well under the $100 cap.

**90K/month Coding Plan usage:**
- NAGME Phase A–E: ~8K calls (current estimate)
- Phase 5 E2: ~15K calls
- Phase 6 E3: ~500 calls
- **Total: ~24K calls, 27% of budget.**

---

## 16. Verification ritual — before claiming any phase done

For each phase, the developer runs:

1. `pytest tests/ -q` (NAGME) — **must be 121+ passing**.
2. `pytest tests/ -q` (bridLLM) — **must be 485+ passing**.
3. If the phase touched `nagme.router.archive`: a round-trip test
   against a live 1000-row fixture.
4. If the phase touched bridLLM `_compound_path`: `py -m eval smoke`
   — 4 health checks must pass.
5. If the phase modified the behavior-vector schema: both
   `test_router_behavior.py` AND bridLLM's `test_router_archive.py`
   import-compat tests.
6. Memory updates: `MEMORY.md` pointer added; `HANDOFF.md` refreshed
   with current state; if production behavior changed, a line in
   `SESSION_CHECKPOINT_*.md`.

No phase is done until all of these pass. Evidence before assertions.

---

## 17. Open questions to resolve before Phase 0 starts

- **Q1:** Does `nag_mapelites_qd_part2.py` contain a `SparseArchiveGrid`
  class ready to lift, or does the extraction require writing one from
  scratch? (Check during Phase 0.1 start; if latter, add ~2h.)
- **Q2:** Does bridLLM's current `nemotron_metric` emit the
  `(query, response, score, feedback)` tuple that our dual-write
  harvester needs? (Answer from `ARCHITECTURE_REVIEW_2026-04-17.md`:
  yes, returns `dspy.Prediction(score=..., feedback=...)`. Good.)
- **Q3:** Is the NAGME archive going to live at a shared path, or
  per-project? (Propose: `~/.nagme/archives/bridllm.sqlite` — bridLLM
  writes here; NAGME reads here for E2/E3.)
- **Q4:** Does the Coding Plan support the concurrency the E2 sweep
  needs? (Empirically: 5–10 calls/min under throttle; 15K calls at
  5/min = 50h. Need concurrency or chunked runs. Flag in Phase 5
  setup.)

---

## 18. Why this plan is worth executing (one paragraph)

We are in a unique position: one developer owns both a production
hybrid-LLM system matching frontier quality, and the open-source QD
library that production system has already committed to importing. No
other lab in the world has a publicly deployable 97%-of-Opus system
paired with a full QD-NAS research lineage. The workshop-minimum claim
(production A/B shows QD router matches hand-tuned cascade at 30%
lower latency) is directly falsifiable in ≤ 2 weeks of production
traffic. The disruptive claim (QD discovers routers that generalize
zero-shot across paradigms and task families) chains three independent
pieces of evidence, each falsifiable on its own budget. We do this
plan because every step has positive expected value independent of
the next step, and together they make a claim nobody else can make.
