"""NAGME — MAP-Elites quality-diversity engine over neural architecture spaces."""

from nagme.core import (
    BehaviorFn,
    FitnessFn,
    FitnessResult,
    Genome,
    Mutator,
)
from nagme.mapelites import Grid, Searcher

__all__ = [
    "BehaviorFn",
    "FitnessFn",
    "FitnessResult",
    "Genome",
    "Grid",
    "Mutator",
    "Searcher",
]

__version__ = "0.1.0"
