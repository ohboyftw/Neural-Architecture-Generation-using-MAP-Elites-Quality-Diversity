# NAGME Examples

Runnable end-to-end demos for the NAGME MAP-Elites engine. Each script runs on
CPU in well under 60 seconds and writes artifacts (grid snapshots, SQLite
archives) to `examples/output/<name>/` — which is gitignored.

| Example | What it shows | Runtime |
|---|---|---|
| `openmythos_search.py` | OpenMythos config-space search with `FunctionEvaluator` + `EvaluatorContext` (falls back to `SyntheticFitness` if `open_mythos` isn't installed) | ~8s |
| `nb201_cached_demo.py` | 500-iter MAP-Elites on NB201 via a lazy `CachedFitness` mapping (same shape as `CachedFitness.from_nb201`) | ~3s |
| `router_hello_bridllm.py` | Toy 3-paradigm router over `SparseArchiveGrid` with Pareto-dominance selection | ~1s |
| `dspy_seeded_demo.py` | Simulated `PaperSeeder` output + `SyntheticFitness` MAP-Elites iteration on NB201 | ~3s |

Each example prints final QD stats (`coverage`, `qd_score`, `max_fitness`,
`num_elites`) on the final log line.

## Running

```bash
py examples/openmythos_search.py
py examples/nb201_cached_demo.py
py examples/router_hello_bridllm.py
py examples/dspy_seeded_demo.py
```

## CLI demo

`cli_demo.yaml` drives the `nagme` CLI end-to-end against the scaffold search
space + `SyntheticFitness`. No external deps.

```bash
py -m nagme run --config examples/cli_demo.yaml
```

Writes `grid.json` + checkpoints to `examples/output/cli_demo/`.

## Evaluator API

All four scripts use the P0 `Evaluator` contract:

```python
from nagme import EvaluatorContext, FunctionEvaluator

with EvaluatorContext(evaluator) as fitness_fn:
    searcher = Searcher(..., fitness_fn=fitness_fn)
    searcher.run(num_iterations=...)
```

`EvaluatorContext` runs `setup()` on `__enter__` and `teardown()` on `__exit__`,
and hands the Searcher an `as_fitness_fn`-wrapped closure that never raises.
