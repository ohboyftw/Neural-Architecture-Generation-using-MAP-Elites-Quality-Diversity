# Grids: dense vs sparse

NAGME supports two archive shapes with different trade-offs.

## Dense `Grid` (`nagme.mapelites.Grid`)

- Fixed-shape N-dimensional array of cells.
- Continuous behavior descriptors bucketed into bins defined by `bounds`.
- O(1) lookup, natural for QD sweeps with a small number of dimensions.
- Used by the core `Searcher` loop.

## Sparse `SparseArchiveGrid` (`nagme.router`)

- SQLite-backed, keyed by discrete categorical descriptors.
- Designed for paradigm-routing use cases (bridLLM downstream consumer).
- Persists across runs; cells materialize only when an elite lands there.

## When to pick which

- **Dense** — optimizing inside a single architecture family with a handful
  of continuous behavior axes.
- **Sparse** — routing across many paradigms or when descriptors are
  categorical and the archive is sparse by construction.

See [`archive_bridge`](../api/archive_bridge.md) for lossy conversion
between the two.
