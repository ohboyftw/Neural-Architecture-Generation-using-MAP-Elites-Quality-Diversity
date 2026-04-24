"""Router archive — paradigm-routing MAP-Elites backed by SQLite.

Designed for consumption by bridLLM (`app/router_archive.py`) and for
cross-domain transfer studies (E2/E3 in IMPLEMENTATION_PLAN_PHASE_F.md).

Public surface:
    SparseArchiveGrid       — categorical MAP-Elites grid with SQLite persistence
    ResultsTracker          — streaming fitness aggregator
    BehaviorVector          — typed categorical behavior descriptor
    RouterConfig            — dispatchable compute-paradigm config
    FitnessTuple            — (judge_score, p50_latency_ms, cost_usd)
"""

from nagme.router.archive import ResultsTracker, SparseArchiveGrid
from nagme.router.behavior import BehaviorVector, FitnessTuple, RouterConfig

__all__ = [
    "BehaviorVector",
    "FitnessTuple",
    "ResultsTracker",
    "RouterConfig",
    "SparseArchiveGrid",
]
