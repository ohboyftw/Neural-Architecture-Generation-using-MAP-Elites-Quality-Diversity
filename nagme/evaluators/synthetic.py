"""SyntheticFitness — deterministic pseudo-fitness for tests + sanity runs.

Score is derived from a stable hash of genome.arch_id, mapped to [0, 100].
Optional Gaussian noise models measurement variance without needing a real
training loop.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

from nagme.core import FitnessResult


class SyntheticFitness:
    """Evaluator returning deterministic-per-seed scores from genome.arch_id.

    Suitable for: unit tests, CI smoke runs, MAP-Elites methodology
    experiments where the fitness surface only needs to be reproducible, not
    meaningful.
    """

    def __init__(self, seed: int = 0, noise_std: float = 0.0) -> None:
        self._seed = seed
        self._noise_std = noise_std

    def setup(self) -> None:
        return None

    def evaluate(self, genome: Any) -> FitnessResult:
        # Deterministic base score from hash(seed, arch_id).
        h = hashlib.sha256(f"{self._seed}:{genome.arch_id}".encode()).digest()
        base = int.from_bytes(h[:8], "big") / (2**64) * 100.0

        if self._noise_std > 0.0:
            # Use a per-call rng seeded by (seed, arch_id) so noise is also
            # reproducible.
            rng = random.Random((self._seed, genome.arch_id).__hash__())
            base += rng.gauss(0.0, self._noise_std)
            base = max(0.0, min(100.0, base))

        return FitnessResult(
            score=base,
            metadata={
                "arch_id": genome.arch_id,
                "synthetic": True,
                "seed": self._seed,
                "noise_std": self._noise_std,
            },
        )

    def teardown(self) -> None:
        return None
