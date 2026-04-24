# Implementation Plan — OpenMythos Training Loop + Modal Sweep

**Status:** ready for parallel-session execution
**Date:** 2026-04-20
**Owner:** TBD (parallel agent)
**Read first:** `HANDOFF.md`, `PREPRINT_OUTLINE.md`. This doc is self-contained
but those give the surrounding context.

---

## 0. The 60-second context

NAGME has a QD-NAS engine that proposed 33 OpenMythos architectures (E2 archive)
ranked by **Zen-Score proxy fitness** — log-variance of activations minus a
parameter-count penalty. **No actual training has happened.** Reviewers will
(rightly) ask: does the proxy correlate with real val-loss?

This work-stream answers that. We:
1. Make OpenMythos actually trainable (it currently has model code but no
   training loop, no dataset loader, no eval).
2. Train ~30 archive configs (top-10 + 10 random + 10 worst-fitness) on
   a tiny LM benchmark (wikitext-2 char-level or tiny-shakespeare).
3. Compute Spearman ρ between Zen-Score and real val-loss.
4. Headline number for the paper.

**Budget cap: $25 cloud spend, hard.** Local CPU portion is free.

---

## 1. Goals (in priority order)

1. **G1 — Reproducible training loop for OpenMythos.** A maintained
   maintainer can clone our fork, run `py scripts/train_mythos.py
   --config configs/tiny.json`, and get a converged val-loss in <30
   minutes on a CPU laptop.
2. **G2 — Validate the Zen-Score proxy.** Compute rank correlation
   between proxy fitness and real val-loss across ≥20 configs. Report
   Spearman ρ + p-value.
3. **G3 — Real Pareto front for the paper.** Plot val-loss vs param
   count for the trained archive subset. Identify top-3 architectures
   that beat a hand-tuned baseline at lower param count.
4. **G4 — Modal deployment artifact.** A working `modal_train_mythos.py`
   we can re-use for any future Mythos sweep.

## 2. Non-goals (cut if you find yourself doing these)

- ❌ Full pretraining on a real corpus (C4, RedPajama). Tiny tasks only.
- ❌ Mixed precision / FSDP / pipeline parallelism. Single GPU only.
- ❌ HuggingFace Transformers integration. Stay close to the OpenMythos
  source as written.
- ❌ Improving the OpenMythos model code itself. Wrapping only.
- ❌ Re-running QD discovery. Use the existing E2 archive.
- ❌ Touching `nagme/` library code. Pure-additive in `mythos_train/` and
  `scripts/`.

## 3. Repo layout (what to create)

```
vendor/
└── openmythos/
    ├── __init__.py
    └── main.py              # paste from experiments_open_mythos_main.py.txt
                             # verbatim — no edits

mythos_train/                # new package, this work-stream's home
├── __init__.py
├── data.py                  # dataset loaders (tiny-shakespeare, wikitext)
├── tokenizer.py             # byte-level (char) tokenizer; minimal
├── train.py                 # training loop, AdamW + cosine LR
├── eval.py                  # val-loss + perplexity
├── checkpoint.py            # save/load MythosConfig + state_dict
└── modal_app.py             # Modal wrapper around train.py

configs/                     # ready-to-train MythosConfig JSONs
├── tiny.json                # smoke-test config (1-layer, dim=32)
├── baseline.json            # hand-curated reasonable default
└── archive/                 # extracted from mapelites_archive_*.json
    ├── top10/*.json
    ├── random10/*.json
    └── worst10/*.json

scripts/
├── extract_archive_configs.py    # archive JSON → 30 config JSONs
├── train_mythos.py               # CLI: train one config locally
├── sweep_local.py                # serial sweep over a config dir (CPU)
├── sweep_modal.py                # parallel sweep on Modal
└── analyze_proxy_vs_real.py      # Spearman ρ + Pareto plot

experiments/output/
└── mythos_training/              # all sweep outputs land here
    ├── runs/<config_id>/
    │   ├── val_loss.json
    │   ├── train_curve.csv
    │   └── checkpoint.pt
    └── proxy_vs_real_<ts>.json   # final aggregate

tests/
├── test_mythos_data.py
├── test_mythos_train_smoke.py    # 1-step training doesn't crash
└── test_extract_archive.py
```

## 4. Architecture decisions (locked, don't re-litigate)

- **Dataset:** tiny-shakespeare (1 MB, char-level). Wikitext-2 backup if
  shakespeare proves too small to differentiate configs. Both download
  free via HuggingFace `datasets` or raw URL.
- **Tokenizer:** byte-level (256 vocab + special tokens). Avoid BPE
  setup overhead. OpenMythos's existing vocab_size param handles this.
- **Sequence length:** 128. Matches the LockedDims used in E1/E2.
- **Optimizer:** AdamW, lr=3e-4, weight_decay=0.1, warmup 200 steps,
  cosine to 0.
- **Training budget per config:** 2000 steps, batch_size=32 → ~8M
  tokens seen. Enough to differentiate, fits in <15 min on A10G.
- **Eval:** every 500 steps + final. Report best val-loss.
- **Determinism:** seed=0 for data shuffling + init. Same seed across
  configs so differences come from architecture, not init noise.
- **Cloud:** Modal, A10G or T4. NOT A100 — overkill, burns budget.
- **Concurrency on Modal:** 4 parallel containers. With 30 configs ×
  ~10 min each, that's ~75 min wall clock at ~$1.10/hr × 4 = **~$5.50**.

## 5. The tasklist (granular, in dependency order)

Each task has: ID, what, where, how to verify it's done.

### Phase A — Make OpenMythos trainable locally (CPU)

**A1. Vendor OpenMythos source.**
- `cp experiments_open_mythos_main.py.txt vendor/openmythos/main.py`
- Add `vendor/openmythos/__init__.py` exporting `MythosConfig`,
  `OpenMythos` for clean imports.
- Verify: `py -c "from vendor.openmythos.main import OpenMythos, MythosConfig; m = OpenMythos(MythosConfig()); print(sum(p.numel() for p in m.parameters()))"`
  prints a parameter count without exception.

**A2. Build minimal byte-level tokenizer.**
- `mythos_train/tokenizer.py` — `class ByteTokenizer` with `encode(str) -> Tensor`,
  `decode(Tensor) -> str`, and a `vocab_size` attribute (256 + 2 specials = 258).
- Write `tests/test_mythos_data.py::test_byte_tokenizer_roundtrip` covering
  unicode, empty string, special chars.

**A3. Tiny-shakespeare data loader.**
- `mythos_train/data.py` — `def load_tiny_shakespeare() -> tuple[str, str]`
  returning train/val text (90/10 split). Cache locally to
  `~/.cache/nagme/tiny_shakespeare.txt` on first run; download from
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt.
- `def make_batches(text, tokenizer, seq_len, batch_size, seed) ->
  Iterator[tuple[LongTensor, LongTensor]]` — yields (input, target)
  pairs forever, shuffled.
- Test: `test_loader_yields_correct_shape`.

**A4. Training loop.**
- `mythos_train/train.py` — `def train_one_config(config: MythosConfig,
  dataset_name: str, n_steps: int, batch_size: int, lr: float,
  out_dir: Path) -> dict` returning `{best_val_loss, train_curve,
  param_count, checkpoint_path}`.
- Loop: for each step, sample batch → forward → cross-entropy → backward
  → AdamW step → cosine LR. Eval every 500 steps.
- Handle MoE router-loss if OpenMythos returns it (check what
  `OpenMythos.forward` returns; may be `(logits, aux_loss)`).
- Handle `ACTHalting` — if it returns a halting loss, add it.
- Spectral-radius monitor: log `model.recurrent_block.get_A().abs().max()`
  every eval. **Abort training if > 5.0** (loop is diverging; config
  is unstable).

**A5. CLI entry point.**
- `scripts/train_mythos.py --config <path> --steps 2000 --out <dir>`
- Loads `MythosConfig` from JSON via `MythosConfig(**json.load(...))`.
- Calls `train_one_config`.
- Writes `out_dir/val_loss.json` + `out_dir/train_curve.csv` +
  `out_dir/checkpoint.pt`.
- Verify: smoke-run on `configs/tiny.json` (dim=32, 1 prelude/coda
  layer, 4 loop iters) — should converge in ~5 min on CPU laptop and
  produce val_loss < 3.0.

**A6. Smoke test.**
- `tests/test_mythos_train_smoke.py::test_one_step_runs` — instantiate
  tiny config, run 1 forward + backward, assert no NaN, no exception,
  param-count > 0.

### Phase B — Extract archive configs

**B1. Read existing E2 archive.**
- Source: `experiments/output/mapelites_archive_1776627670.json`
- Has 33 elites with `genome` dict + `fitness` (Zen-Score proxy) +
  `behavior`.

**B2. Build the 30-config sample.**
- `scripts/extract_archive_configs.py` — load archive, sort elites by
  fitness descending. Take:
  - `top10/`: 10 highest-fitness elites
  - `worst10/`: 10 lowest-fitness elites (must be valid configs — drop
    any with `fitness == -inf`)
  - `random10/`: 10 randomly-sampled NEW genomes (use
    `random_mythos_genome` with seed=1) that are NOT in the archive
- Write each as `configs/archive/{group}/{i:02d}_<arch_id>.json`
- Each JSON file contains the full `MythosGenome.to_dict()` plus
  `_metadata: {source: "top10|worst10|random10", proxy_fitness: float}`.
- Verify: `ls configs/archive/*/*.json | wc -l` = 30.

**B3. Local serial sweep (CPU sanity check).**
- `scripts/sweep_local.py --config-dir configs/archive --steps 500`
- Run on 3 configs only (one from each group) to verify the loop
  works end-to-end before paying for Modal.
- ~30 min total CPU time.
- Verify: each run produces `val_loss.json` with finite values.

### Phase C — Modal deployment

**C1. Modal credentials check.**
- `modal token new` if not already set up (user has it from bridLLM).
- Test: `modal run --help` returns without auth error.

**C2. Modal app definition.**
- `mythos_train/modal_app.py` — define `app = modal.App("mythos-train")`
  with `@app.function(gpu="A10G", timeout=1800)` decorator on a
  `train_remote(config_dict, dataset_name, n_steps)` function.
- Mount `vendor/openmythos`, `mythos_train`, and the tokenizer.
- Image: `modal.Image.debian_slim().pip_install("torch==2.5.1",
  "datasets", "tqdm")`.
- Returns the same dict as `train_one_config`.

**C3. Modal smoke test (1 config).**
- `modal run mythos_train/modal_app.py::train_remote --config-path
  configs/tiny.json` — 5-min run on the cheap config, ~$0.10 spend.
- Verify: returns `val_loss < 3.0`, matches local CPU result within
  10% (allows for GPU non-determinism).

**C4. Parallel sweep driver.**
- `scripts/sweep_modal.py --config-dir configs/archive --steps 2000
  --max-parallel 4 --budget-cap 25`
- Submits all 30 configs in parallel batches of 4.
- Tracks cumulative cost: 30 configs × ~10 min × $1.10/hr / 60 ≈ $5.50
  expected; abort if estimate exceeds `--budget-cap`.
- Each config's result lands at `experiments/output/mythos_training/runs/<arch_id>/`.

**C5. Run the sweep.**
- Live: `py scripts/sweep_modal.py --config-dir configs/archive
  --steps 2000 --max-parallel 4 --budget-cap 25`
- Wall-clock estimate: 75-90 min.
- **Pre-flight checklist before launching:**
  - [ ] All 3 local CPU smoke runs succeeded
  - [ ] Modal smoke test (C3) returned plausible val-loss
  - [ ] `--budget-cap` is set
  - [ ] Background-task tracking ID noted

### Phase D — Analysis

**D1. Spearman ρ.**
- `scripts/analyze_proxy_vs_real.py --runs-dir
  experiments/output/mythos_training/runs/`
- Compute `(proxy_fitness, real_val_loss)` pairs across all 30 runs.
- Use `scipy.stats.spearmanr`. Report ρ + p-value.
- **Hypothesis:** ρ < -0.5 (proxy correlates negatively with val-loss
  because lower val-loss = better, higher proxy = better).
- Print to stdout + write JSON summary to `experiments/output/proxy_vs_real_<ts>.json`.

**D2. Pareto-front plot.**
- Same script: matplotlib scatter — x=param_count, y=val_loss, color
  by group (top10=blue, random10=grey, worst10=red).
- Annotate the Pareto-optimal points (lowest val-loss for each
  param-count band).
- Save to `experiments/output/mythos_pareto_<ts>.png`.

**D3. Stability sanity check.**
- For any config that aborted on spectral-radius > 5.0, log it
  separately. If > 20% of configs aborted, the spectral threshold is
  too tight → relax to 10.0 and re-run those.

### Phase E — Documentation

**E1. Update HANDOFF.md** with the experiment row (call this E9).
- Headline: "Mythos training validation: Spearman ρ between Zen-Score
  proxy and real val-loss = X.XX (n=30, p<0.05)."

**E2. Update PREPRINT_OUTLINE.md.**
- Replace the "Synthetic-fitness caveat" line under Section 5 limitations
  with the validation result.
- Add Figure 7: Pareto front, Table 4: top-3 trained elites with
  param-count + val-loss vs hand-tuned baseline.

**E3. Open question to resolve before paper claim.**
- If ρ > -0.5, the proxy is too weak. **Don't fudge.** Update the paper
  claim to "the QD engine generalizes; the Zen-Score proxy is too
  noisy and a learned ranker is needed." That's still publishable.

## 6. Failure modes + recovery

| Failure | Likelihood | Recovery |
|---|---|---|
| OpenMythos source has missing imports / Python 3.13 incompat | Med | Pin Python 3.11 in Modal image; fix imports if shallow |
| MoE forward returns aux loss in unexpected shape | High | Inspect actual return tuple in A4; handle both `Tensor` and `(Tensor, Tensor)` |
| Spectral radius blows up on >50% configs | Med | Relax abort threshold; if still bad, add gradient clipping at 1.0 |
| Tiny-shakespeare too small to differentiate configs (all val-loss within 0.1) | Med | Switch to wikitext-2-raw (12 MB); 4× tokens, more signal |
| Modal cost exceeds budget mid-sweep | Low | `--budget-cap` aborts; resume by re-running with `--skip-existing` |
| Some configs fail in vendored OpenMythos (e.g. n_kv_heads incompatible with dim) | High | Catch in `train_one_config`, return `{val_loss: inf, error: ...}`; analysis script handles them |
| All 30 configs converge to same val-loss | Low | Means tiny-shakespeare is too easy. Switch to wikitext-2; lengthen training to 5000 steps |

## 7. Validation gates (do not skip)

After each phase, run the gate. Don't proceed if it fails.

- **Gate after Phase A:** `tests/test_mythos_train_smoke.py` passes,
  `py scripts/train_mythos.py --config configs/tiny.json --steps 200`
  produces `val_loss < 4.0`.
- **Gate after Phase B:** `ls configs/archive/*/*.json | wc -l` == 30,
  serial sweep on 3 configs all return finite val_loss.
- **Gate after Phase C3:** Modal smoke test val-loss within 10% of
  matching local CPU run.
- **Gate after Phase C5:** ≥25 of 30 configs returned finite val-loss
  (tolerate up to 5 spectral aborts / NaN).
- **Gate after Phase D:** Either ρ < -0.5 (proxy validated) or you've
  drafted the honest "proxy is weak" paragraph for the paper.

## 8. Deliverables

At completion, this work-stream should produce:

1. `vendor/openmythos/main.py` — vendored upstream source (~1000 lines, no edits)
2. `mythos_train/` package — ~500 lines new code
3. `scripts/` — 5 CLI utilities, ~300 lines total
4. `configs/archive/` — 30 ready-to-train config JSONs
5. `tests/` — 3 new test files, ~150 lines, all passing
6. `experiments/output/mythos_training/runs/` — 30 directories with
   training curves + checkpoints
7. `experiments/output/proxy_vs_real_<ts>.json` — Spearman result
8. `experiments/output/mythos_pareto_<ts>.png` — Pareto plot
9. Updates to `HANDOFF.md` (new row) + `PREPRINT_OUTLINE.md`
   (Figure 7, Table 4)

**Total new code:** ~1000 lines across `mythos_train/` + `scripts/` + tests.
**Total Modal spend:** target $5-10, hard cap $25.
**Total wall-clock for parallel agent:** ~6-8 hours focused work + 90 min
sweep (during which the agent can do the analysis-script writing).

## 9. Things to confirm with the originating session before starting

The parallel agent should ping the original user/session for:

1. **Modal account confirmation** — has billing alerts set up at $25?
2. **GPU preference** — A10G ($1.10/hr) is the recommended default; does
   user prefer T4 ($0.60/hr) for further savings if results don't need it?
3. **Dataset preference** — tiny-shakespeare (smaller, faster) vs
   wikitext-2 (larger, more signal). Plan defaults to shakespeare.
4. **Sweep size** — plan calls for 30 configs (top10 + random10 + worst10).
   Acceptable, or scale to 50 / shrink to 15?
5. **License** — `vendor/openmythos/main.py` will inherit OpenMythos's
   upstream license (need to check what kyegomez/OpenMythos actually
   licenses under; assume MIT). Add `vendor/openmythos/LICENSE` copy.

If the agent can't reach the user, **default to the values in the plan
and proceed**. They are all reversible.

## 10. Hand-off checklist for parallel session start

When the parallel agent picks this up:
- [ ] Read this doc top to bottom
- [ ] Read `HANDOFF.md` Sections "What this project is now" + "Experiments completed"
- [ ] Verify branch state with `git status`; create branch
      `feature/mythos-training` for this work
- [ ] Create the directory skeleton in §3 with empty stubs
- [ ] Create TaskList entries for A1-A6, B1-B3, C1-C5, D1-D3, E1-E3
- [ ] Mark A1 as in_progress and start
