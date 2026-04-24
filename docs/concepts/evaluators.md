# Evaluators

An `Evaluator` maps a genome to a scalar fitness. NAGME's engine only cares
that the evaluator satisfies the `Evaluator` protocol from `nagme.core`.

## Built-ins

- `SyntheticFitness` — deterministic surrogate, useful for smoke tests and
  MAP-Elites mechanics without needing real training.
- `CachedFitness` — wraps another evaluator and memoizes results keyed by
  genome hash. Cheap short-circuit when the same architecture reappears.
- `SpectralProxy` — zero-cost proxy score from the architecture's operator
  spectrum (see `nagme/evaluators/spectral_proxy.py`).

## Contract

Implement `evaluate(genome, ctx: EvaluatorContext) -> float`. The engine
passes through an `EvaluatorContext` so evaluators can access shared state
(budget, device, cache) without global singletons.

See the [API reference](../api/evaluators.md).
