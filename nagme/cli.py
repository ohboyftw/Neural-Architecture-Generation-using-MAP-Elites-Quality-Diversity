"""nagme CLI — run/eval/stats/bridge-archive subcommands.

Reads a YAML RunConfig, instantiates protocol-conformant objects from registered
factories, and drives Searcher.run(). Signal handling: SIGINT → checkpoint +
exit 130. Pydantic validation errors → exit 1. Other runtime errors → exit 2.
"""

from __future__ import annotations

import contextlib
import json
import logging
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import click
import yaml
from pydantic import ValidationError

from nagme.configs.schema import RunConfig
from nagme.core import FitnessResult
from nagme.mapelites import Grid, Searcher
from nagme.runners import ProcessPoolRunner, Runner, SerialRunner

logger = logging.getLogger(__name__)


# ── Factories ──────────────────────────────────────────────────────────────


def _build_search_space(name: str, _args: dict[str, Any] | None = None):
    """Returns (genome_cls, mutator, behavior_fn, random_genome_fn)."""
    if name == "scaffold":
        from nagme.integrations.scaffold_search import (
            ScaffoldGenome,
            ScaffoldMutator,
            random_scaffold_genome,
            scaffold_behavior_simple,
        )

        rng = random.Random(0)
        return (
            ScaffoldGenome,
            ScaffoldMutator(rng=rng),
            scaffold_behavior_simple,
            lambda: random_scaffold_genome(rng=rng),
        )
    if name == "nagme_native":
        from nagme.integrations.nagme_native import (
            LegacyMutator,
            get_arch_spec_class,
            legacy_behavior_fn,
            random_legacy_genome,
        )

        return (
            get_arch_spec_class(),
            LegacyMutator(),
            legacy_behavior_fn,
            random_legacy_genome,
        )
    raise click.ClickException(f"unknown search_space: {name!r}")


def _build_evaluator(name: str, args: dict[str, Any]):
    if name == "synthetic":
        from nagme.evaluators import SyntheticFitness

        return SyntheticFitness(**args)
    if name == "cached":
        from nagme.evaluators import CachedFitness

        return CachedFitness(**args)
    if name == "spectral_proxy":
        from nagme.evaluators import SpectralProxyFitness

        if SpectralProxyFitness is None:
            raise click.ClickException("spectral_proxy unavailable: torch not installed")
        return SpectralProxyFitness(**args)
    raise click.ClickException(f"unknown evaluator: {name!r}")


def _build_runner(name: str, args: dict[str, Any]) -> Runner:
    if name == "serial":
        return SerialRunner()
    if name == "process_pool":
        return ProcessPoolRunner(**args)
    if name == "modal":
        from nagme.runners import ModalRunner

        return ModalRunner(**args)
    raise click.ClickException(f"unknown runner: {name!r}")


# ── Helpers ────────────────────────────────────────────────────────────────


def _load_config(path: Path) -> RunConfig:
    raw = yaml.safe_load(path.read_text())
    return RunConfig.model_validate(raw)


def _save_grid(grid: Grid, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "grid.json"
    grid.save_json(out)
    return out


def _make_fitness_fn(evaluator) -> Callable[[Any], FitnessResult]:
    from nagme.core import as_fitness_fn

    return as_fitness_fn(evaluator)


# ── CLI ────────────────────────────────────────────────────────────────────


@click.group()
def main() -> None:
    """NAGME — MAP-Elites quality-diversity over neural architecture spaces."""


@main.command("run")
@click.option(
    "--config", "config_path", type=click.Path(exists=True, path_type=Path), required=True
)
@click.option("--resume", "resume_path", type=click.Path(exists=True, path_type=Path), default=None)
def run_cmd(config_path: Path, resume_path: Path | None) -> None:
    try:
        cfg = _load_config(config_path)
    except ValidationError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)

    genome_cls, mutator, behavior_fn, random_fn = _build_search_space(cfg.search_space, None)
    evaluator = _build_evaluator(cfg.evaluator, cfg.evaluator_args)
    runner = _build_runner(cfg.runner, cfg.runner_args)

    if resume_path is not None:
        grid = Grid.load_json(resume_path, genome_cls=genome_cls)
        click.echo(f"resumed from {resume_path} (total_evaluations={grid.total_evaluations})")
    else:
        bounds = cfg.grid.behavior_bounds
        grid = Grid(
            behavior_dims=cfg.grid.behavior_dims,
            resolution=cfg.grid.resolution,
            behavior_bounds=bounds,
            genome_cls=genome_cls,
        )

    try:
        evaluator.setup()
    except Exception as exc:
        click.echo(f"evaluator.setup() failed: {exc!r}", err=True)
        sys.exit(2)

    searcher = Searcher(
        grid=grid,
        mutator=mutator,
        behavior_fn=behavior_fn,
        fitness_fn=_make_fitness_fn(evaluator),
        random_genome_fn=random_fn,
        runner=runner,
    )

    # Seed if empty.
    if len(grid._cells) == 0 and cfg.seed_count > 0:
        seeds = [random_fn() for _ in range(cfg.seed_count)]
        searcher.initialize(seeds)

    checkpoint_every = max(1, cfg.log_every * 10)
    output_dir = cfg.output_dir

    try:
        for i in range(cfg.num_iterations):
            searcher.step()
            if cfg.log_every and i % cfg.log_every == 0:
                logger.info("iter %d: %s", i, grid.stats())
            if (i + 1) % checkpoint_every == 0:
                _save_grid(grid, output_dir)
    except KeyboardInterrupt:
        _save_grid(grid, output_dir)
        click.echo("interrupted — checkpoint saved", err=True)
        with contextlib.suppress(Exception):
            evaluator.teardown()
        sys.exit(130)
    except Exception as exc:
        click.echo(f"run failed: {exc!r}", err=True)
        _save_grid(grid, output_dir)
        with contextlib.suppress(Exception):
            evaluator.teardown()
        sys.exit(2)

    _save_grid(grid, output_dir)
    with contextlib.suppress(Exception):
        evaluator.teardown()

    stats = grid.stats()
    click.echo(json.dumps(stats, indent=2))


@main.command("eval")
@click.option(
    "--genome", "genome_path", type=click.Path(exists=True, path_type=Path), required=True
)
@click.option("--evaluator", "evaluator_name", type=str, default="synthetic")
@click.option("--search-space", "search_space", type=str, default="scaffold")
@click.option("--cache", "cache_path", type=click.Path(path_type=Path), default=None)
def eval_cmd(
    genome_path: Path,
    evaluator_name: str,
    search_space: str,
    cache_path: Path | None,
) -> None:
    genome_cls, _, _, _ = _build_search_space(search_space, None)
    genome = genome_cls.from_dict(json.loads(genome_path.read_text()))

    args: dict[str, Any] = {}
    if cache_path is not None:
        args["cache_path"] = str(cache_path)
    evaluator = _build_evaluator(evaluator_name, args)
    try:
        evaluator.setup()
        result = evaluator.evaluate(genome)
    finally:
        with contextlib.suppress(Exception):
            evaluator.teardown()

    click.echo(result.model_dump_json(indent=2))


@main.command("stats")
@click.option("--grid", "grid_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--top-k", "top_k", type=int, default=5)
def stats_cmd(grid_path: Path, top_k: int) -> None:
    data = json.loads(grid_path.read_text())
    if data.get("version") != "1":
        click.echo(f"grid format version mismatch: {data.get('version')}", err=True)
        sys.exit(1)

    fits = [e["fitness"] for e in data["elites"]]
    num_elites = len(fits)
    total_cells = data["resolution"] ** data["behavior_dims"]
    coverage = num_elites / total_cells if total_cells > 0 else 0.0
    qd_score = sum(fits)
    top = sorted(fits, reverse=True)[:top_k]

    click.echo(f"num_elites: {num_elites}")
    click.echo(f"coverage:   {coverage:.4f}")
    click.echo(f"qd_score:   {qd_score:.4f}")
    click.echo(f"top_{top_k}:       {[round(f, 4) for f in top]}")


@main.command("bridge-archive")
@click.option("--from", "from_path", type=click.Path(path_type=Path), required=True)
@click.option("--to", "to_path", type=click.Path(path_type=Path), required=True)
def bridge_archive_cmd(from_path: Path, to_path: Path) -> None:
    try:
        from nagme import archive_bridge  # type: ignore[attr-defined]
    except ImportError:
        click.echo(
            "nagme.archive_bridge is not available yet (Stream D). "
            "This command delegates to that module once it lands.",
            err=True,
        )
        sys.exit(1)

    try:
        archive_bridge.run(from_path, to_path)
    except Exception as exc:
        click.echo(f"bridge-archive failed: {exc!r}", err=True)
        sys.exit(1)
