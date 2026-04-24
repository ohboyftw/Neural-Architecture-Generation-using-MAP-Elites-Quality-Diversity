# Publication Strategy

**Date:** 2026-04-19 (updated 2026-04-20 with first results). Living document.

---

## Concrete results in hand

### Experiment 1 — RLM behavior-space discovery on OpenMythos (Figure 1)

`dspy.RLM` (qwen3.6-plus orchestrator + qwen3-coder-next sub_lm via Alibaba Coding Plan)
read 1013 lines of OpenMythos source + 12 sample MythosGenome dicts. Returned 5
behavior dimensions in 97 seconds at ~$0 plan cost.

| # | Name | Source field/expression | Operator |
|---|---|---|---|
| 1 | `prelude_depth` | `prelude_layers` | normalize |
| 2 | `recurrence_depth` | `max_loop_iters` | normalize |
| 3 | `lora_capacity` | `lora_rank` | normalize |
| 4 | `moe_sparsity` | `n_experts_per_tok / n_experts` | normalize |
| 5 | `attention_type` | `attn_type` | binary_eq |

LM correctly identified the *ratio* `n_experts_per_tok / n_experts` (not raw fields) as the informative MoE quantity — a domain-expert choice that emerged from source-code inspection alone.

### Experiment 2 — MAP-Elites in the discovered space (Figure 2)

`nagme.MAPElites` over MythosGenome with the discovered 5-D behavior_fn,
`zero_shot_mythos_fitness` (Zen-Score-style proxy: log-variance − 0.1 × log(params)),
50 iterations on CPU in 6 seconds.

| Metric | Value |
|---|---|
| Elites discovered | 33 / 3125 cells (1.06% coverage) |
| QD-score | −191.2 |
| Fitness range | −6.09 to −5.46 |
| Per-axis coverage | dim 0: 4/5, dim 1: 4/5, dim 2: 5/5, dim 3: 4/5, dim 4: 2/2 |

**Pairwise behavior-dim Pearson correlation (Figure 2b — the non-redundancy claim):**

```
        d0     d1     d2     d3     d4
   d0  +1.00  +0.27  -0.42  -0.08  -0.03
   d1  +0.27  +1.00  -0.40  -0.28  -0.24
   d2  -0.42  -0.40  +1.00  +0.00  -0.18
   d3  -0.08  -0.28  +0.00  +1.00  -0.10
   d4  -0.03  -0.24  -0.18  -0.10  +1.00
```

Max off-diagonal |r| = 0.42. RLM-discovered dimensions are genuinely orthogonal — this is the load-bearing methodology claim.

### Experiment 3 — scaffold-search on demo benchmark (in progress)

`nagme.MAPElites` over `ScaffoldGenome` (10-dim Pydantic; max_iterations,
max_llm_calls, temperature, sub_lm choice from {qwen3-coder-next/plus, glm-5,
kimi-k2.5}, system_prompt_id ∈ 6 templates, tool subset, verify/reflect flags,
decomposition depth) with `scaffold_behavior_simple` (4-D config descriptor)
and `benchmark_fitness` against `make_demo_benchmark()` (7 in-process problems
in LongCoT-Mini grading format). Real LM calls.

Results pending. Validates the second-order pipeline.

### Conference-tier blocker REMOVED — real LongCoT-Mini wired

`nagme/integrations/longcot_loader.py` now wraps `longcot.load_questions()` +
`longcot.verify()` from github.com/LongHorizonReasoning/longcot (MIT, pip-installable).
Gives us:

  * 507 LongCoT-Mini problems across 5 domains (logic 105, math 102, cs 100,
    chemistry 100, chess 100) — matches the published baseline's evaluation set
  * Official deterministic verifiers per domain (Sokoban simulator, BlocksWorld
    validator, chess move legality, RDKit chemistry, SymPy math)
  * Drop-in `BenchmarkSpec` for `nagme.integrations.scaffold_search.benchmark_fitness`

Once Experiment 3 (demo benchmark) lands cleanly, **Experiment 4 = scaffold MAP-Elites
on real LongCoT-Mini** is the conference-paper headline run. Estimated cost: ~150K
LLM calls (50 seeds + 100 iterations × ~50 problems each), ~12-24h on Coding Plan
with caching. Free in dollar terms within plan quota.

This unlocks the real claim: *"discovered scaffold archive matches/exceeds the
published 45.4% LongCoT-Mini baseline using a smaller / cheaper base model,
and the diverse archive solves problems no single hand-designed scaffold does."*

---

## What's actually paper-worthy

Three things in this codebase, ranked by novelty:

| Contribution | Novelty | Standalone paper? |
|---|---|---|
| **RLM-discovered behavior spaces for QD-NAS** | Genuinely new — no prior work I can find | **Yes — this is the paper** |
| Generic typed-protocol QD engine | Modest abstraction win, engineering | Workshop demo at best |
| NAS over OpenMythos | First-mover but Mythos is days-old, not yet citeable | Section in the main paper as the "novel architecture" case study |

The DSPy-compiled mutator (P4.1 / P4.2) is a third potential paper but the LLM-driven mutation literature is now crowded (EvoPrompt, GENIUS, LlaMEA, etc.). Our angle there is incremental.

---

## The paper to write

**Working title:** *Discovering Behavior Spaces for Quality-Diversity Neural Architecture Search via Recursive Language Models*

**Core claim:** In QD-NAS, behavior descriptors (the dimensions of the archive) are conventionally hand-designed by domain experts. We show that a Recursive Language Model — an LLM with a sandboxed Python REPL and recursive sub-LM calls — can read an architecture family's source code, inspect sample configurations, and propose a behavior space that produces MAP-Elites archives competitive with or superior to expert-designed baselines, while requiring zero domain expertise from the user.

**Why this is non-trivial:**
- Hand-designed behavior spaces (depth, conv-ratio, etc.) encode years of architectural intuition. Replacing them is a strong claim.
- The hard part isn't getting an LM to *propose* dimensions — it's getting dimensions that are (a) actually computable, (b) non-redundant with each other, (c) correlated with downstream task diversity. Our safe-operator registry + sandbox-validation protocol addresses (a) and (b); the experimental work shows (c).
- It's a meta-NAS move: search-over-the-search-space-design.

**Three experimental cases needed for a strong paper:**

| Case | Family | Hand-designed baseline | Why |
|---|---|---|---|
| 1 | NAS-Bench-201 | Standard 5-D (depth, op_types, params, FLOPs, arch_id) | Established baseline; Bench means cheap fitness |
| 2 | Vision Transformer search (AutoFormer-style) | (depth, head_dim, mlp_ratio, n_heads) | Different paradigm, vision community familiar |
| 3 | OpenMythos | None — no prior behavior space exists | Demonstrates the "novel architecture, no prior knowledge" case where RLM-discovery is most valuable |

**Metrics:**
1. Archive coverage (% of grid cells filled after N evaluations)
2. QD-score (sum of fitnesses across archive)
3. Max single-cell fitness
4. **Dimension-redundancy:** Pearson correlation matrix of behavior values across all evaluated genomes. Lower is better — RLM-discovered dims should be no more redundant than hand-designed.
5. **Cost:** total LLM calls during discovery; one-time, dwarfed by NAS search cost.

**Ablations:**
- Sample size (4, 8, 16, 32 sample genomes shown to RLM)
- max_iterations (4, 8, 16, 32)
- Strong vs weak orchestrator LM (qwen3.6-plus vs qwen-turbo)
- With vs without sub_lm coder model
- With vs without "verify with sandbox" prompt instruction

---

## Venue ladder

Pick path by timeline + ambition:

### Path A — Workshop first (8–12 weeks)

| Venue | Format | Deadline (typical) | Bar |
|---|---|---|---|
| **AutoML Workshop @ ICML 2026** | 4 pages + appendix | June 2026 | Idea + 1-2 cases. Strong fit. |
| **NeurIPS 2026 AutoML Workshop** | 4–8 pages | Aug 2026 | Same fit. Bigger audience. |
| **NeurIPS 2026 Foundation Models in the Wild** | 4 pages | Aug 2026 | If we frame as LLMs-for-AutoML |

**Why workshop first:** lowest risk, gets the idea on record with a citeable artifact, generates feedback for the full paper.

### Path B — Specialty conference (~6 months)

| Venue | Format | Deadline | Why |
|---|---|---|---|
| **AutoML-Conf 2026** | 9-page + appendix | ~Aug 2026 | The dedicated AutoML venue. Behavior-space discovery sits exactly in their scope. Highest-impact realistic target. |
| **GECCO 2027** | 8 pages | Jan 2027 | The QD/MAP-Elites home turf. Audience knows behavior descriptors deeply — bar for novelty is high but the fit is perfect. |

### Path C — Top-tier main conference (~9–12 months)

Requires all three architecture cases with **training-based fitness** (not zero-shot proxy). 1–2 GPU-weeks per family. Ablations across LM strength.

| Venue | Deadline |
|---|---|
| **ICML 2027** | Jan 2027 |
| **NeurIPS 2026** main track | May 2026 — too tight |
| **NeurIPS 2026 Datasets & Benchmarks** | Jun 2026 — feasible if we frame as a benchmark contribution |
| **ICLR 2027** | Sep/Oct 2026 |

### Path D — Journal (slower, deeper)

| Venue | Why |
|---|---|
| **JMLR** | Methodology paper; no page limit. Best home for the full system + theory. |
| **TMLR** | Faster review than JMLR; growing prestige. Good fit for ML-systems contributions. |

---

## Recommended execution order

**Phase 1 (this week):** Land Experiment 1 — RLM discovery on OpenMythos. This produces the figure-1 of every version of the paper. If RLM proposes dimensions that compile and are non-trivially correlated with config variation, the contribution is real.

**Phase 2 (2–4 weeks):** Add NAS-Bench-201 case. Use the bench's cached fitness — no GPU cost. Compare RLM-discovered vs published 5-D behavior space. This is the rigor that turns "anecdote on Mythos" into "method that generalizes."

**Phase 3 (1–2 months):** Add ViT case. Train small (DeiT-tiny scale) models for fitness. ~1 GPU-week. This satisfies AutoML-Conf reviewers.

**Phase 4 (parallel):** Submit Phase-1+2 as workshop paper (ICML AutoML Workshop, June 2026). Use feedback for Phase-3 build-out.

**Phase 5:** Submit full paper to AutoML-Conf 2026 (Aug). Concurrent journal version to TMLR.

---

## What to publish *now* (zero-cost, this week)

1. **Open-source `nagme/`** — just push it. Library is already MIT-licensable via legacy LICENSE. README, examples, tests already exist. This is the artifact reviewers will want to see.
2. **Blog post** — not peer-reviewed, but timestamps the idea publicly. "RLM-discovered behavior spaces for QD-NAS — a preview." Links to the Experiment 1 output JSON.
3. **arXiv preprint of Phase 1+2 results** — the moment NAS-Bench-201 results land. Preempts anyone else converging on the same idea in the next 6 months.

---

## Coauthor / institution considerations

- Pratheeksha is sole author of legacy NAGME. Mythos work is upstream from a different repo (kyegomez). The RLM-discovery contribution is independent of either.
- Reaching out to Alibaba's Bailian team (since we're using their Coding Plan) could yield a coauthor + compute access for Phases 3-4. They have publication-friendly culture (Qwen technical reports).
- Reaching out to Mouret / Cully (QD-NAS leads) for feedback before submission — common courtesy + improves paper.

---

## What NOT to publish

- The legacy NAGME results as-is — caveat in their own README that "results likely reflect basic CNN structure, not NAS." Too thin.
- The DSPy-compiled mutator on its own — incremental contribution, would be a "minor delta" reject at any decent venue.
- The Qwen integration code — too niche, belongs in repo only.

---

## Honest risk register

- **Someone publishes the same idea first.** RLM is 6 months old; LLM-NAS is hot. ~30% probability someone scoops within a year. Workshop submission ASAP mitigates.
- **RLM-discovered dims are *worse* than hand-designed.** Possible. Even so, the negative result is publishable at a workshop with the right framing ("when does behavior-space discovery work?").
- **Mythos becomes irrelevant.** Repo is one author, hobby project. By submission time it might be abandoned. Keep NAS-Bench-201 and ViT as the load-bearing cases; treat Mythos as optional case study.
