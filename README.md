# NAG-ME-QD
### Neural Architecture Generation with MAP-Elites Quality-Diversity Optimization

An independent research project that automatically discovers diverse, high-performing neural network architectures using evolutionary MAP-Elites optimization, zero-shot evaluation proxies, and multi-paradigm search across convolutional, transformer, and recurrent operations.

> **Author:** Pratheeksha Aravind  
> **Status:** Work in progress

---

## What it does

Instead of designing a single best architecture, NAG-ME-QD maintains an archive of diverse high-performing architectures, each occupying a unique region of a behavior space (5D in the legacy code — see note below). This means the system discovers many creative solutions rather than converging on one.

The core loop:
1. Generate candidate architectures (random init or mutation of existing elites)
2. Evaluate fitness via zero-shot proxies (no full training needed)
3. Place into the MAP-Elites archive based on behavioral fingerprint
4. Repeat, with elites used as parents for future mutations

Top architectures from the archive are then fully trained for final evaluation.

---

## Results

Experiment run: 20 MAP-Elites iterations, zero-shot evaluation mode, CIFAR-10

| Model | Architecture | Val Accuracy | Params |
|---|---|---|---|
| Top-1 (overall) | Hybrid (conv-dominant) | 54.4% | 40,842 |
| Top-2 (overall) | Hybrid (conv-dominant) | 56.1% | 56,330 |
| Best Transformer | Hybrid (transformer-dominant) | 58.0% | 57,482 |
| Best Recurrent | DAG (recurrent-dominant) | 44.3% | 77,194 |

Archive: 24 elites discovered, QD score 11.99, max fitness 0.612

> **Note:** Results likely reflect basic CNN structure and training hyperparameters more than the NAS components — this was caused by silent shape-mismatch swallowing and an `AdaptiveChannelLayer` that created untrained adapters at runtime. P1.1 (2026-04-19) makes the runtime failure mode visible (logged warning + explicit `requires_grad=False`) and wires an `expected_inputs=` constructor path through every operation class (`ConvOperation`, `SepConvOperation`, `DilConvOperation`, `TransformerOperation`, `RecurrentOperation`, `IdentityOperation`, `PoolingOperation`) and the `create_operation` factory. Callers that know the candidate upstream channel counts now get trainable pre-registered adapters; callers that don't fall back to the loud runtime path. See `DESIGN.md` for the refactor in progress.

Experiment data and trained weights are available on [Hugging Face](https://huggingface.co/datasets/Nozomi1856/NAG-MEQD-Experiment-Data).

---

## File structure

```
nag-meqd/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── DESIGN.md                               # Library refactor + integration design
│
├── legacy/                                 # Frozen reproduction scripts (not public API)
│   ├── README.md
│   ├── NAG_MEQD_Complete_SelfContained.ipynb   ← start here for the legacy notebook
│   ├── nag_mapelites_qd.py                 # Legacy: architecture specs, cells, operations
│   ├── nag_mapelites_qd_part2.py           # Legacy: evaluator, mutator, MAP-Elites
│   └── nag_mapelites_qd_main.py            # Legacy: pipeline orchestration + baselines
│
├── nagme/                                  # Reusable MAP-Elites engine
│   ├── core.py                             # Genome, Mutator, FitnessResult protocols
│   ├── mapelites.py                        # Generic Grid + Searcher
│   └── integrations/
│       ├── nagme_native.py                 # Wrapper around the legacy arch space
│       ├── openmythos.py                   # NAS over OpenMythos config space
│       ├── dspy_mutator.py                 # LM-guided mutator (DSPy)
│       ├── dspy_seeder.py                  # RLM literature → genomes
│       └── dspy_behavior_discovery.py      # RLM behavior-space discovery
│
├── examples/
│   └── openmythos_search.py                # Runnable end-to-end demo
│
└── tests/                                  # Smoke tests for every contract boundary
```

**Behavior space:** 5 dimensions in the legacy code (depth_ratio, conv_ratio,
transformer_ratio, recurrent_ratio, connectivity). The original "32D" claim was
aspirational — never implemented. The new `nagme/` engine is generic over
behavior dimensionality; integrations declare their own.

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

---

## Quickstart (Google Colab)

The recommended way to run this is via the included Colab notebook, which handles setup, Google Drive checkpointing, and result downloads automatically.

1. Upload `legacy/NAG_MEQD_Complete_SelfContained.ipynb` to Google Colab
2. Run the setup cell (installs dependencies)
3. Configure iterations, eval mode, and dataset in the config cell
4. Run

---

## Local setup

```bash
git clone https://github.com/Nozomi1856/Neural-Architecture-Generation-using-MAP-Elites-Quality-Diversity.git
cd Neural-Architecture-Generation-using-MAP-Elites-Quality-Diversity

# Editable install of the new nagme/ library
pip install -e .

# Or for the legacy scripts only:
pip install -r requirements.txt

# Run legacy pipeline
python legacy/nag_mapelites_qd_main.py --version v1 --quick

# Run new OpenMythos search demo
# Pin to a known-good OpenMythos commit before running:
#   pip install 'git+https://github.com/kyegomez/OpenMythos.git@COMMIT_SHA'
python examples/openmythos_search.py
```

Requires Python 3.10+, PyTorch 2.1+. GPU recommended but not required.

---

## Architecture search space

Three cell types:
- **DAG cells** — directed acyclic graph with flexible topology
- **DARTS cells** — differentiable architecture search cells
- **Hybrid cells** — mix of the above

Three operation types across cells:
- Convolutional (standard convs, depthwise, dilated)
- Transformer (multi-head attention, feedforward)
- Recurrent (LSTM, GRU)

Behavior space (legacy code): 5 dimensions — depth_ratio, conv_ratio, transformer_ratio, recurrent_ratio, connectivity. The `nagme/` engine is generic over behavior dimensionality; each integration declares its own descriptor.

---

## Citation

If you use this work, please credit:

```
Pratheeksha Aravind. NAG-ME-QD: Neural Architecture Generation with MAP-Elites
Quality-Diversity Optimization. Work in progress, 2026.
GitHub: https://github.com/Nozomi1856/Neural-Architecture-Generation-using-MAP-Elites-Quality-Diversity
```

---

## License

MIT
