"""Built-in Evaluator implementations for NAGME."""

from nagme.evaluators.cached import CachedFitness
from nagme.evaluators.synthetic import SyntheticFitness

# SpectralProxyFitness lazy-imports torch; attempt it but don't break on miss.
try:
    from nagme.evaluators.spectral_proxy import SpectralProxyFitness

    _HAS_SPECTRAL = True
except ImportError:
    _HAS_SPECTRAL = False
    SpectralProxyFitness = None  # type: ignore[assignment]

__all__ = ["CachedFitness", "SpectralProxyFitness", "SyntheticFitness"]
