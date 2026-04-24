"""Archive analysis tool — loads any nagme.Grid JSON dump and prints
the statistics we'll need for paper figures:

  * Cell coverage + filled-cell distribution per axis
  * Fitness distribution: max, mean, std, top-k
  * Pairwise behavior-dim correlation (Pearson) — the "non-redundancy" metric
  * Per-category breakdown if metadata includes a `category` key

Usage:
    py experiments/analyze_archive.py experiments/output/mapelites_archive_*.json
    py experiments/analyze_archive.py experiments/output/scaffold_archive_*.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = mean(xs), mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx2 = sum((x - mx) ** 2 for x in xs)
    sy2 = sum((y - my) ** 2 for y in ys)
    denom = (sx2 * sy2) ** 0.5
    return cov / denom if denom > 1e-12 else 0.0


def analyze(path: Path) -> None:
    data = _load(path)
    print(f"\n=== {path.name} ===")
    print(f"behavior_dims: {data['behavior_dims']}  resolution: {data['resolution']}")
    print(f"genome_cls:    {data.get('genome_cls', '?')}")

    elites = data["elites"]
    n = len(elites)
    total_cells = data["resolution"] ** data["behavior_dims"]
    coverage = n / total_cells

    fits = [e["fitness"] for e in elites]
    print(f"\nelites: {n}  coverage: {coverage:.4f} ({n}/{total_cells})")
    print(f"fitness: max={max(fits):.4f} mean={mean(fits):.4f} std={pstdev(fits):.4f} min={min(fits):.4f}")

    # Top 5
    top = sorted(elites, key=lambda e: e["fitness"], reverse=True)[:5]
    print(f"\nTop 5 by fitness:")
    for i, e in enumerate(top, 1):
        print(f"  #{i}  fit={e['fitness']:.4f}  behavior={e['behavior']}")

    # Per-axis filled-cell distribution (which dims actually vary)
    print("\nPer-axis cell coverage (which behavior dims discriminate):")
    for d in range(data["behavior_dims"]):
        unique_vals = sorted({tuple(e["cell_idx"])[d] for e in elites})
        print(f"  dim {d}: {len(unique_vals)} distinct values across elites — {unique_vals}")

    # Pairwise correlation between behavior values
    print("\nPairwise Pearson correlation between behavior dims (lower = less redundant):")
    behaviors = [e["behavior"] for e in elites]
    dims = data["behavior_dims"]
    print("       " + "  ".join(f"d{j:>2}" for j in range(dims)))
    for i in range(dims):
        row = [_pearson([b[i] for b in behaviors], [b[j] for b in behaviors]) for j in range(dims)]
        print(f"  d{i:>2}  " + "  ".join(f"{v:+.2f}" for v in row))

    # Category breakdown if metadata has it
    cats = Counter()
    for e in elites:
        cat = e.get("metadata", {}).get("category")
        if cat:
            cats[cat] += 1
    if cats:
        print("\nPer-category elite counts:")
        for c, n in cats.most_common():
            print(f"  {c}: {n}")

    print(f"\nstats from grid: {data.get('stats', {})}")


def main() -> None:
    if len(sys.argv) < 2:
        # Default: analyze every archive in experiments/output/
        out_dir = Path(__file__).resolve().parent / "output"
        paths = sorted(out_dir.glob("*archive*.json"))
        if not paths:
            print("No archive files found. Pass paths explicitly.", file=sys.stderr)
            sys.exit(1)
    else:
        paths = [Path(p) for p in sys.argv[1:]]
    for p in paths:
        analyze(p)


if __name__ == "__main__":
    main()
