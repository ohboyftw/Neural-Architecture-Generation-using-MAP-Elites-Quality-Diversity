"""Sparse MAP-Elites archive for paradigm routing.

Different from `nagme.mapelites.Grid` in three ways:

1. **Categorical axes.** The behavior vector is a tuple of enum values, not
   continuous floats. Cell key is `BehaviorVector.cell_key()` — a canonical
   JSON string — so the archive stays readable when new axes are added.

2. **Multi-objective fitness.** Elites are selected by Pareto dominance (or
   a user-supplied scalarizer) over `(judge_score, p50_latency_ms,
   cost_usd)` rather than a single float.

3. **SQLite-backed persistence.** At Phase 1 we expect 60K+ GEPA-500
   rollouts to stream in; in-memory + JSON snapshots don't scale cleanly
   to that volume when the process restarts. The archive opens a SQLite
   file on construction and upserts on `add()`. In-memory-only usage is
   supported by passing `path=None`.

No deps beyond stdlib. Concurrency: SQLite's default WAL mode handles
concurrent readers + one writer fine for bridLLM's production path
(cascade writes sequentially from `_compound_path`). Do not use this
from multiple writer processes without external locking.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from nagme.router.behavior import BehaviorVector, FitnessTuple, RouterConfig

_SCHEMA = """
CREATE TABLE IF NOT EXISTS elites (
    cell_key       TEXT PRIMARY KEY,
    config_json    TEXT NOT NULL,
    judge_score    REAL NOT NULL,
    p50_latency_ms REAL NOT NULL,
    cost_usd       REAL NOT NULL,
    updated_at     REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS rollouts (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    cell_key       TEXT NOT NULL,
    config_json    TEXT NOT NULL,
    judge_score    REAL NOT NULL,
    p50_latency_ms REAL NOT NULL,
    cost_usd       REAL NOT NULL,
    created_at     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rollouts_cell ON rollouts(cell_key);
"""

Scalarizer = Callable[[FitnessTuple], float]


@dataclass(frozen=True)
class Elite:
    """A stored archive entry."""

    behavior: BehaviorVector
    config: RouterConfig
    fitness: FitnessTuple


# ---------------------------------------------------------------------------
# SparseArchiveGrid
# ---------------------------------------------------------------------------


class SparseArchiveGrid:
    """Categorical sparse MAP-Elites grid.

    Usage:

        archive = SparseArchiveGrid(path=Path("~/.nagme/archives/bridllm.sqlite").expanduser())
        bv = BehaviorVector(
            latency_bucket="5-20s", cost_bucket="<0.001",
            task_type="reasoning", context_size="1-8k", tool_usage="none",
        )
        cfg = RouterConfig(paradigm="bon", model="qwen3.5:397b-cloud", bestofn_n=3)
        fit = FitnessTuple(judge_score=4.2, p50_latency_ms=18000, cost_usd=0.0)

        archive.add(bv, cfg, fit)              # records rollout + maybe upgrades elite
        elite = archive.get_elite(bv)          # None if cell empty
        top = archive.top_k(10, by="judge_score")

    Selection rule: an incoming `(config, fitness)` replaces the current
    cell elite if the new fitness **Pareto-dominates** the old, OR if a
    `scalarizer` is provided and produces a strictly higher value.
    """

    def __init__(
        self,
        path: Path | str | None = None,
        scalarizer: Scalarizer | None = None,
    ):
        """
        Args:
            path: SQLite file. `None` → in-memory only. Parent dir is
                created if it doesn't exist.
            scalarizer: optional `FitnessTuple -> float` for cells where
                Pareto dominance is ambiguous. If not provided, only
                Pareto-dominating fitnesses replace elites.
        """
        self._scalarizer = scalarizer
        self._lock = threading.Lock()

        if path is None:
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
            self.path: Path | None = None
        else:
            self.path = Path(path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode = WAL")

        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ---- write path --------------------------------------------------------

    def add(
        self,
        behavior: BehaviorVector,
        config: RouterConfig,
        fitness: FitnessTuple,
    ) -> bool:
        """Record a rollout and (maybe) upgrade the cell elite.

        Returns True if this call replaced (or populated) the cell elite.
        """
        import time

        now = time.time()
        cell = behavior.cell_key()
        cfg_json = config.to_json()

        with self._lock:
            self._conn.execute(
                "INSERT INTO rollouts"
                " (cell_key, config_json, judge_score, p50_latency_ms, cost_usd, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    cell,
                    cfg_json,
                    fitness.judge_score,
                    fitness.p50_latency_ms,
                    fitness.cost_usd,
                    now,
                ),
            )

            current = self._get_elite_row(cell)
            accept = current is None or self._should_replace(
                current_fitness=current[1], new=fitness
            )

            if accept:
                self._conn.execute(
                    "INSERT INTO elites"
                    " (cell_key, config_json, judge_score, p50_latency_ms, cost_usd, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT(cell_key) DO UPDATE SET"
                    "   config_json=excluded.config_json,"
                    "   judge_score=excluded.judge_score,"
                    "   p50_latency_ms=excluded.p50_latency_ms,"
                    "   cost_usd=excluded.cost_usd,"
                    "   updated_at=excluded.updated_at",
                    (
                        cell,
                        cfg_json,
                        fitness.judge_score,
                        fitness.p50_latency_ms,
                        fitness.cost_usd,
                        now,
                    ),
                )
            self._conn.commit()

        return accept

    def _should_replace(self, *, current_fitness: FitnessTuple, new: FitnessTuple) -> bool:
        if new.dominates(current_fitness):
            return True
        if self._scalarizer is not None:
            return self._scalarizer(new) > self._scalarizer(current_fitness)
        return False

    # ---- read path ---------------------------------------------------------

    def get_elite(self, behavior: BehaviorVector) -> Elite | None:
        """Return the current elite for a cell, or None if empty."""
        row = self._get_elite_row(behavior.cell_key())
        if row is None:
            return None
        cfg, fit = row
        return Elite(behavior=behavior, config=cfg, fitness=fit)

    def _get_elite_row(self, cell_key: str) -> tuple[RouterConfig, FitnessTuple] | None:
        cur = self._conn.execute(
            "SELECT config_json, judge_score, p50_latency_ms, cost_usd"
            " FROM elites WHERE cell_key = ?",
            (cell_key,),
        )
        r = cur.fetchone()
        if r is None:
            return None
        cfg = RouterConfig.from_json(r[0])
        fit = FitnessTuple(judge_score=r[1], p50_latency_ms=r[2], cost_usd=r[3])
        return cfg, fit

    def top_k(self, k: int, by: str = "judge_score") -> list[Elite]:
        """Return top-k elites sorted by one of the fitness axes.

        `by` in {'judge_score', 'p50_latency_ms', 'cost_usd', 'scalarized'}.
        For latency and cost, lower is better (ascending sort).
        """
        if by == "scalarized":
            if self._scalarizer is None:
                raise ValueError("scalarized ordering requires a scalarizer")
            elites = list(self.iter_elites())
            elites.sort(key=lambda e: self._scalarizer(e.fitness), reverse=True)  # type: ignore[misc]
            return elites[:k]

        order = "DESC" if by == "judge_score" else "ASC"
        if by not in {"judge_score", "p50_latency_ms", "cost_usd"}:
            raise ValueError(f"unsupported 'by' axis: {by}")

        cur = self._conn.execute(
            f"SELECT cell_key, config_json, judge_score, p50_latency_ms, cost_usd"
            f" FROM elites ORDER BY {by} {order} LIMIT ?",
            (k,),
        )
        return [
            Elite(
                behavior=BehaviorVector.from_cell_key(r[0]),
                config=RouterConfig.from_json(r[1]),
                fitness=FitnessTuple(judge_score=r[2], p50_latency_ms=r[3], cost_usd=r[4]),
            )
            for r in cur.fetchall()
        ]

    def iter_elites(self) -> Iterator[Elite]:
        cur = self._conn.execute(
            "SELECT cell_key, config_json, judge_score, p50_latency_ms, cost_usd FROM elites"
        )
        for r in cur:
            yield Elite(
                behavior=BehaviorVector.from_cell_key(r[0]),
                config=RouterConfig.from_json(r[1]),
                fitness=FitnessTuple(judge_score=r[2], p50_latency_ms=r[3], cost_usd=r[4]),
            )

    # ---- stats -------------------------------------------------------------

    def cell_count(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM elites")
        return int(cur.fetchone()[0])

    def rollout_count(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM rollouts")
        return int(cur.fetchone()[0])

    def coverage(self) -> dict[str, int]:
        """Per-axis unique-value counts (crude diversity metric).

        Useful to detect archives that converged to one corner of the
        behavior space — which is the E8 failure mode NAGME is already
        designed to detect via composite-nudge discovery.
        """
        counts: dict[str, set[str]] = {
            "latency_bucket": set(),
            "cost_bucket": set(),
            "task_type": set(),
            "context_size": set(),
            "tool_usage": set(),
        }
        for elite in self.iter_elites():
            for axis in counts:
                counts[axis].add(getattr(elite.behavior, axis))
        return {k: len(v) for k, v in counts.items()}

    # ---- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SparseArchiveGrid:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# ResultsTracker — streaming aggregate over rollouts
# ---------------------------------------------------------------------------


class ResultsTracker:
    """Streaming aggregator over rollouts, independent of the archive.

    Useful when you want per-cell statistics (mean score, P50 latency,
    variance) without loading every row through SQL. bridLLM's harvester
    feeds both the archive (for elite bookkeeping) and a tracker (for
    monitoring dashboards).

    Keeps online mean, min, max, and Welford's variance per cell. No
    per-sample storage — constant memory per cell.
    """

    def __init__(self) -> None:
        self._stats: dict[str, dict[str, float]] = {}
        self._n: dict[str, int] = {}

    def record(self, behavior: BehaviorVector, fitness: FitnessTuple) -> None:
        cell = behavior.cell_key()
        n_old = self._n.get(cell, 0)
        n_new = n_old + 1
        self._n[cell] = n_new

        s = self._stats.setdefault(
            cell,
            {
                "sum_score": 0.0,
                "min_score": float("inf"),
                "max_score": float("-inf"),
                "m2_score": 0.0,
                "mean_score": 0.0,
                "sum_latency_ms": 0.0,
                "sum_cost_usd": 0.0,
            },
        )

        s["sum_score"] += fitness.judge_score
        s["sum_latency_ms"] += fitness.p50_latency_ms
        s["sum_cost_usd"] += fitness.cost_usd
        s["min_score"] = min(s["min_score"], fitness.judge_score)
        s["max_score"] = max(s["max_score"], fitness.judge_score)

        # Welford online variance
        delta = fitness.judge_score - s["mean_score"]
        s["mean_score"] += delta / n_new
        s["m2_score"] += delta * (fitness.judge_score - s["mean_score"])

    def stats(self, behavior: BehaviorVector) -> dict[str, float] | None:
        cell = behavior.cell_key()
        if cell not in self._stats:
            return None
        s = self._stats[cell]
        n = self._n[cell]
        variance = (s["m2_score"] / (n - 1)) if n > 1 else 0.0
        return {
            "n": n,
            "mean_score": s["mean_score"],
            "min_score": s["min_score"],
            "max_score": s["max_score"],
            "variance_score": variance,
            "mean_latency_ms": s["sum_latency_ms"] / n,
            "mean_cost_usd": s["sum_cost_usd"] / n,
        }

    def cells(self) -> list[BehaviorVector]:
        return [BehaviorVector.from_cell_key(k) for k in self._stats]
