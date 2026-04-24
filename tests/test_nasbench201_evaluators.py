"""Factory functions in nasbench201 that return Evaluator instances."""

from __future__ import annotations

import random as _random

from nagme.core import Evaluator, FitnessResult
from nagme.integrations.nasbench201 import (
    nb201_synthetic_evaluator,
    nb201_cached_evaluator,
    random_nb201_genome,
)


def test_nb201_synthetic_evaluator_is_evaluator():
    ev = nb201_synthetic_evaluator()
    assert isinstance(ev, Evaluator)


def test_nb201_synthetic_evaluator_scores_valid_genome():
    ev = nb201_synthetic_evaluator()
    g = random_nb201_genome(_random.Random(0))
    result = ev.evaluate(g)
    # Synthetic proxy is in [50, 95] for valid cells, -inf for disconnected.
    assert result.score > 0 or result.error is not None


def test_nb201_cached_evaluator_wraps_api():
    class _MockApi:
        def query_index_by_arch(self, arch_str):
            return 0

        def get_more_info(self, idx, dataset, hp, is_random):
            return {"test-accuracy": 93.4}

    ev = nb201_cached_evaluator(_MockApi())
    assert isinstance(ev, Evaluator)
    ev.setup()
    g = random_nb201_genome(_random.Random(0))
    result = ev.evaluate(g)
    assert result.score == 93.4
