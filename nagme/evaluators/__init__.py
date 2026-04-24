"""Built-in Evaluator implementations for NAGME.

Every class here satisfies nagme.core.Evaluator. Import only what you need
to keep import-time side effects (e.g. torch) optional.
"""

from nagme.evaluators.cached import CachedFitness
from nagme.evaluators.synthetic import SyntheticFitness

__all__ = ["CachedFitness", "SyntheticFitness"]
