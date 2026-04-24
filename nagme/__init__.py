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
from nagme.runners import ProcessPoolRunner, Runner, SerialRunner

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
    "ProcessPoolRunner",
    "Runner",
    "Searcher",
    "SerialRunner",
    "as_fitness_fn",
]

__version__ = "0.1.0-p0"
