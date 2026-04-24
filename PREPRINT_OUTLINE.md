# arXiv Preprint Outline — NAGME

**Date:** 2026-04-20. Working draft based on completed experiments E1/E1b/E1c
+ E7/E8/E8b. PUBLICATION.md remains the venue/strategy doc; this is the
paper structure.

---

## Working title

**"Prompt-Conditional Behavior-Space Discovery for Quality-Diversity
Neural Architecture Search"**

Alternative shorter: **"RLM-Discovered Behavior Spaces for QD-NAS"**

The first title captures the actual finding (the discovery's quality
depends measurably on prompt structure); the second is cleaner but less
specific.

## Abstract (≈180 words)

Quality-diversity neural architecture search relies on hand-designed
*behavior descriptors* — the dimensions of the MAP-Elites archive — to
spread search across phenotypically distinct regions. Designing these
descriptors requires architectural intuition that ranges from tedious
(NAS-Bench-201) to absent (newly-released model families). We
investigate whether a Recursive Language Model (an LLM with a sandboxed
Python REPL and recursive sub-LM calls) can replace the human in this
loop. Across two architecture families — NAS-Bench-201's cell space
(8 derived features) and OpenMythos's recurrent-depth transformer
(9 hyperparameter fields) — we find that **the discovery's quality is
prompt-conditional**: a naive prompt collapses to identity-mapping the
most obvious scalar fields, while a 30-line prompt that demands
composite expressions and gives worked examples produces orthogonal
axes that beat hand-curated dimensions by 33% QD-score and 38%
coverage on NB201. Counterintuitively, a *stricter* prompt that bans
single-field normalization regresses — the LM ignores hard
prohibitions on already-orthogonal feature spaces. We propose a
**diagnostic-conditional protocol**: discover naively, measure
correlation, only nudge if max |r| > 0.5.

## Section structure (8 pages target — workshop variant 4 pages)

### 1. Introduction (¾ page)

Three threads:
1. Hand-designed behavior descriptors are the bottleneck in QD-NAS
2. RLM offers source-code inspection + safe code execution → could
   propose descriptors automatically
3. **Open question we answer:** what makes discovery succeed or fail?
   Answer: prompt structure, conditioned on search-space redundancy.

### 2. Background (½ page)

- MAP-Elites + behavior descriptors (cite Mouret & Clune 2015, Cully et
  al. 2015)
- QD-NAS prior work: AutoFormer behavior axes, NAS-Bench-201 standard
  descriptor sets
- Recursive Language Models (cite the dspy.RLM / RLM paper)
- **Distinguish from:** EvoPrompt, GENIUS, LlaMEA — these search *over
  prompts*; we search *for descriptors that span an architecture
  archive*. Different unit of search.

### 3. Method (1 page)

#### 3.1 Behavior-space discovery pipeline
- `BehaviorSpaceDiscoverer` signature (Figure 3)
- Inputs: source code + N sample genome dicts + allowed operator names
- Output: list of `BehaviorDimSpec` (name + operator + expression + params)
- Safety: whitelisted AST evaluator, no `eval()`. Operators registered
  in `OPERATOR_REGISTRY` only.

#### 3.2 The diagnostic-conditional protocol
1. Run naive prompt → get specs
2. Build `behavior_fn`, evaluate on samples
3. Compute pairwise Pearson |r|
4. **If max |r| > 0.5: re-run with composite-nudge prompt (Figure 4).**
5. Re-evaluate; reject if still > 0.5

#### 3.3 The MAP-Elites loop
- Generic `Grid[T]` + `Searcher[T]` engine
- Same engine drives 3 search spaces in this repo: OpenMythos, NB201,
  and prompt-scaffolds (the latter not used in this paper)

### 4. Experiments (3 pages)

#### 4.1 Setup
- Models: qwen3.6-plus (orchestrator) + qwen3-coder-next (sub_lm),
  via Alibaba Coding Plan
- Total LM cost across all reported experiments: **~1200 calls**
- 12 sample genomes per discovery run, fixed RNG seed
- MAP-Elites: 50 seeds, 2000 iterations, resolution 5 per dim

#### 4.2 NAS-Bench-201 case (Section 4.2 = the headline)
- E7: hand-curated 4-D baseline (param density / skip / sparsity / depth)
  - 53 elites, coverage 8.48%, QD-score 3333, max 78.7
  - **Failure mode:** all top elites collapse to depth=1.00, sparsity=0.00
- E8: naive RLM discovery
  - LM emits 5 single-field normalize specs, max |r|=0.713
  - 5-D MAP-Elites: coverage 1.89%, QD-score 3779
  - **Diagnostic triggers re-run** (max |r| > 0.5)
- **E8b: composite-nudge re-run**
  - 4 composite expressions, max |r|=0.496
  - **Coverage 11.68% (+38% vs hand-curated), QD-score 4435 (+33%),
    max=78.61 (~tied)**

(Figure 5: archive heatmaps side-by-side.)
(Table 1: metric comparison across E7/E8/E8b.)

#### 4.3 OpenMythos case (Section 4.3 = the cross-family validation)
- E1: naive RLM discovery
  - 1/5 composite, max |r|=0.42 (already passes threshold)
  - **Diagnostic does NOT trigger re-run**
- E1b: composite-nudge re-run anyway (ablation)
  - 2/5 composite, max |r|=0.495 — neutral to mild regression
- E1c: strict composite-only nudge (ablation)
  - 1/5 composite, max |r|=0.505 — **regression past threshold**
  - LM ignored explicit prohibitions on banned single-field patterns

(Table 2: prompt-strictness sweep on Mythos.)

#### 4.4 The conditional protocol (Section 4.4)
Combine: NB201 needs the nudge (correlation 0.71 → 0.50), Mythos doesn't
(0.42 unchanged → slight regression with stricter prompts). Frame as a
conditional intervention.

(Figure 6: scatter — naive |r| (x) vs nudged |r| (y) across the two
families. NB201 falls below the y=x line; Mythos above. Diagonal =
no-effect; below-diagonal = nudge helps.)

### 5. Discussion (½ page)

- **Why does prompt strictness regress on Mythos?** Hypothesis: when
  underlying features are already orthogonal, forcing composites trades
  signal for noise. Backed by: Mythos's `lora_rank`/`expert_dim`/
  `loop_iters` are independent in random samples; NB201's features have
  hard combinatorial constraints (`n_none + n_active = 6`).
- **Limitations:** single LM family (Qwen 3 series), zero-shot fitness
  proxies (Zen-Score for Mythos, synthetic for NB201). Conference-tier
  paper would need real cached NB201 fitness + actual training for
  Mythos.

### 6. Related work (¼ page)

- QD-NAS: Mouret/Clune 2015, Cully 2015, AutoFormer
- LLM-as-prompt-search: EvoPrompt, PromptBreeder, GEPA
- LLM-for-NAS: GENIUS, LlaMEA, GPT-NAS
- Closest concurrent: ?? (placeholder — search arXiv before submission)

### 7. Conclusion (¼ page)

The bottleneck in zero-shot QD-NAS isn't the LLM's reasoning — it's the
prompt's specification of what counts as a useful behavior axis. Our
diagnostic-conditional protocol is one defensible default; smarter
in-loop verification (re-prompt when |r| > 0.5 with the empirical
correlation matrix included) is the obvious next step.

### Appendix
- A1: full BehaviorDimSpec schema + safe-eval grammar
- A2: NB201 cell encoding + synthetic fitness derivation
- A3: complete v2/v3 prompt nudge text
- A4: per-family raw RLM responses (`raw_rlm_*.txt`)
- A5: archive JSONs for reproducibility

## Figures + tables manifest

| # | Type | Source data | Status |
|---|---|---|---|
| 1 | Method overview diagram | (hand-drawn) | TODO |
| 2 | Sample genome → cell features → behavior_fn | (hand-drawn) | TODO |
| 3 | DiscoverBehaviorDims signature pseudo-code | `dspy_behavior_discovery.py:236-273` | ready |
| 4 | Composite-nudge prompt (verbatim) | `discover_behavior_space_v2.py:_PROMPT_NUDGE` | ready |
| 5 | NB201 archive heatmap (E7 vs E8 vs E8b) | `nb201_archive_*.json` | needs plot script |
| 6 | Naive vs nudged \|r\| scatter | E1/E1b/E8/E8b summary | needs plot script |
| T1 | NB201 metric comparison (E7/E8/E8b) | this doc + HANDOFF.md | ready |
| T2 | Mythos prompt-strictness sweep | E1/E1b/E1c | ready |
| T3 | Per-family wall-clock + LM-call counts | task outputs | ready |

## Gaps before posting (estimate)

1. **Real NB201 cached fitness.** ~2GB download + replace `synthetic_fitness`
   call with `cached_fitness(api=load_nats_bench(path))`. **Critical** —
   reviewers will note synthetic-fitness caveat. ~2 hours work.
2. **Plot scripts** for Figures 5 and 6. ~1 hour.
3. **Method overview diagram** (Figure 1) — TikZ or matplotlib. ~1 hour.
4. **Concurrent-work search** on arXiv for the past 6 months. ~30 min.
5. **N-seed reruns of E8b and E1b** (currently single seed each — paper
   should report mean ± std across 3+ seeds). ~30 min compute, ~250 calls.

Total: ~5 hours work + 250 calls. Then arXiv-ready.

## Workshop-paper cuts (4-page variant for ICML AutoML)

If targeting the 4-page workshop:
- Drop Section 2 background → fold into intro
- Drop Section 4.4 (conditional protocol) discussion → keep one paragraph
- Drop E1c (strict ablation) → mention in one footnote
- Move Section 5 limitations into conclusion
- Push Mythos to appendix; lead with NB201 result
- Replace Figures 1+2 with one combined diagram

## Order of operations

1. Run real NB201 cached fitness (~2h)
2. Re-run E8b on real data; record true coverage/QD-score
3. Multi-seed reruns of E8b + E1b (3 seeds each)
4. Build plot scripts; generate Figures 5 + 6
5. Search arXiv for concurrent work
6. Draft abstract + intro + method (Sections 1-3)
7. Draft results (Section 4) — fill in tables from re-run data
8. Draft discussion + related work + conclusion
9. arXiv post → submit to ICML AutoML Workshop
