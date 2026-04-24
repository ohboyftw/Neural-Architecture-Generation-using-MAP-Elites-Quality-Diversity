"""NAGME — MAP-Elites quality-diversity engine over neural architecture spaces."""

from nagme.core import (
    BehaviorFn,
    Evaluator,
    EvaluatorContext,
    FitnessFn,
    FitnessResult,
    FunctionEvaluator,
    Genome,
    Mutator,
    as_fitness_fn,
)
from nagme.mapelites import Grid, Searcher

__all__ = [
    "BehaviorFn",
    "Evaluator",
    "EvaluatorContext",
    "FitnessFn",
    "FitnessResult",
    "FunctionEvaluator",
    "Genome",
    "Grid",
    "Mutator",
    "Searcher",
    "as_fitness_fn",
]

__version__ = "0.1.0-p0"
