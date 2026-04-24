# NAGME

MAP-Elites quality-diversity library for **neural architecture search**.

## Install

```
pip install nagme
```

## Why MAP-Elites?

NAGME maintains an archive of diverse high-performing architectures rather
than converging on a single best. Each elite occupies a cell in a behavior
space you define; mutation + cached/proxy fitness drive exploration.

## In 60 seconds

```python
from nagme import Grid, Searcher, EvaluatorContext
from nagme.evaluators import SyntheticFitness
# ... (continued in Getting Started)
```

See [Getting Started](getting-started.md) for a 5-minute NB201 walkthrough.
