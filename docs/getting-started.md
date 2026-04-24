# Getting Started

A 5-minute walkthrough using the NAS-Bench-201 search space.

## Install

```
pip install nagme
```

For NB201 integration extras:

```
pip install 'nagme[vision]'
```

## Run the canned example

```
nagme run examples/nb201_quick.yaml
```

This runs a short MAP-Elites search over NB201 cells with a synthetic
fitness surrogate, populating a 2D behavior grid.

## Minimal Python usage

```python
from nagme import Grid, Searcher, EvaluatorContext
from nagme.evaluators import SyntheticFitness

grid = Grid(shape=(8, 8), bounds=[(0.0, 1.0), (0.0, 1.0)])
evaluator = SyntheticFitness()
# wire a mutator + behavior_fn for your search space, then:
# searcher = Searcher(grid=grid, evaluator=evaluator, ...)
# searcher.run(iterations=200)
```

Next: read the [Concepts](concepts/evaluators.md) pages to understand
evaluators, grids, and runners before plugging in your own search space.
