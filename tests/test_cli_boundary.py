"""Boundary contract tests for nagme.cli + nagme.configs.schema.

Locks down the config-to-CLI contract: every RunConfig literal value must
be dispatchable, invalid configs exit before the Searcher runs, YAML
round-trips preserve config equality, and documented exit codes hold
(0/1/2/130).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from nagme.cli import (
    _build_evaluator,
    _build_runner,
    _build_search_space,
    main,
)
from nagme.configs.schema import GridConfig, RunConfig
from nagme.evaluators import CachedFitness, SyntheticFitness
from nagme.runners import ProcessPoolRunner, Runner, SerialRunner


FIXTURE = Path(__file__).parent / "fixtures" / "tiny_run.yaml"


def _base_config(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    data = yaml.safe_load(FIXTURE.read_text())
    data["output_dir"] = str(tmp_path / "out")
    data.update(overrides)
    return data


def _write_yaml(tmp_path: Path, data: dict[str, Any]) -> Path:
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


# ---------------------------------------------------------------------------
# Literal values are dispatchable
# ---------------------------------------------------------------------------


def test_evaluator_literal_synthetic_dispatches_to_synthetic_fitness() -> None:
    ev = _build_evaluator("synthetic", {})
    assert isinstance(ev, SyntheticFitness)


def test_evaluator_literal_cached_dispatches_to_cached_fitness() -> None:
    ev = _build_evaluator(
        "cached",
        {"cache": {"k": {"val_acc": 0.5}}, "key_fn": lambda g: "k"},
    )
    assert isinstance(ev, CachedFitness)


def test_runner_literal_serial_dispatches_to_serial_runner() -> None:
    r = _build_runner("serial", {})
    assert isinstance(r, SerialRunner)
    assert isinstance(r, Runner)


def test_runner_literal_process_pool_dispatches_to_process_pool_runner() -> None:
    r = _build_runner("process_pool", {"num_workers": 2})
    assert isinstance(r, ProcessPoolRunner)
    assert isinstance(r, Runner)


def test_search_space_literal_scaffold_dispatches_to_scaffold_tuple() -> None:
    genome_cls, mutator, behavior_fn, random_fn = _build_search_space("scaffold", None)
    # All four must be non-None and callable where expected.
    assert genome_cls is not None
    assert hasattr(mutator, "mutate")
    assert callable(behavior_fn)
    assert callable(random_fn)
    # random_fn() must produce something from_dict-able.
    g = random_fn()
    assert hasattr(g, "arch_id")
    assert hasattr(g, "to_dict")


# ---------------------------------------------------------------------------
# Invalid configs fail at validation, before Searcher
# ---------------------------------------------------------------------------


def test_missing_output_dir_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate(
            {
                "search_space": "scaffold",
                "evaluator": "synthetic",
                "grid": {"behavior_dims": 1},
                "num_iterations": 1,
            }
        )


def test_negative_num_iterations_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate(
            {
                "search_space": "scaffold",
                "evaluator": "synthetic",
                "grid": {"behavior_dims": 1},
                "num_iterations": -1,
                "output_dir": "/tmp/x",
            }
        )


def test_zero_behavior_dims_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        GridConfig(behavior_dims=0)


def test_behavior_bounds_wrong_length_raises_at_grid_construction() -> None:
    """Pydantic doesn't cross-validate behavior_bounds length, but Grid does.
    Either level is acceptable — the boundary is 'invalid bounds fail before
    Searcher drives.'"""
    from nagme.mapelites import Grid

    with pytest.raises(ValueError, match="behavior_bounds"):
        Grid(behavior_dims=2, behavior_bounds=[(0.0, 1.0)])  # only 1, need 2


# ---------------------------------------------------------------------------
# CLI exit-code contract
# ---------------------------------------------------------------------------


def test_cli_success_exits_zero(tmp_path: Path) -> None:
    cfg = _write_yaml(tmp_path, _base_config(tmp_path))
    result = CliRunner().invoke(main, ["run", "--config", str(cfg)])
    assert result.exit_code == 0, result.output


def test_cli_validation_error_exits_one(tmp_path: Path) -> None:
    # num_iterations as string triggers pydantic error.
    data = _base_config(tmp_path)
    data["num_iterations"] = "not-an-int"
    cfg = _write_yaml(tmp_path, data)
    result = CliRunner().invoke(main, ["run", "--config", str(cfg)])
    assert result.exit_code == 1


def test_cli_unknown_search_space_exits_nonzero_before_searcher(
    tmp_path: Path,
) -> None:
    """Unknown search_space passes the Literal|str schema fallback but must
    be rejected at CLI dispatch before Searcher runs."""
    data = _base_config(tmp_path, search_space="totally_bogus_xyz")
    cfg = _write_yaml(tmp_path, data)
    result = CliRunner().invoke(main, ["run", "--config", str(cfg)])
    assert result.exit_code != 0
    # Grid output must NOT have been created — Searcher never ran.
    assert not (tmp_path / "out" / "grid.json").exists()


def test_cli_unknown_evaluator_exits_nonzero_before_searcher(tmp_path: Path) -> None:
    data = _base_config(tmp_path, evaluator="no_such_evaluator")
    data["evaluator_args"] = {}
    cfg = _write_yaml(tmp_path, data)
    result = CliRunner().invoke(main, ["run", "--config", str(cfg)])
    assert result.exit_code != 0
    assert not (tmp_path / "out" / "grid.json").exists()


def test_cli_sigint_exits_130(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SIGINT exit code contract: KeyboardInterrupt mid-run → exit 130 +
    checkpoint written."""
    from nagme.mapelites import Searcher

    data = _base_config(tmp_path, num_iterations=1000)
    cfg = _write_yaml(tmp_path, data)

    counter = {"n": 0}

    def fake_step(self: Any) -> dict[str, Any]:
        counter["n"] += 1
        if counter["n"] > 2:
            raise KeyboardInterrupt
        return {"improved": False}

    monkeypatch.setattr(Searcher, "step", fake_step)
    result = CliRunner().invoke(main, ["run", "--config", str(cfg)])
    assert result.exit_code == 130, result.output
    assert (tmp_path / "out" / "grid.json").exists()


# ---------------------------------------------------------------------------
# YAML round-trip: dump → reload → equal
# ---------------------------------------------------------------------------


def test_run_config_yaml_round_trip_preserves_fields(tmp_path: Path) -> None:
    """Serialize a valid RunConfig to YAML, reload, and confirm field equality."""
    original = RunConfig.model_validate(_base_config(tmp_path))

    # Dump via pydantic's mode='json' so paths become strings YAML can round-trip.
    dumped = original.model_dump(mode="json")
    yaml_text = yaml.safe_dump(dumped)
    reloaded_raw = yaml.safe_load(yaml_text)
    reloaded = RunConfig.model_validate(reloaded_raw)

    assert reloaded.search_space == original.search_space
    assert reloaded.evaluator == original.evaluator
    assert reloaded.evaluator_args == original.evaluator_args
    assert reloaded.grid.behavior_dims == original.grid.behavior_dims
    assert reloaded.grid.resolution == original.grid.resolution
    assert reloaded.runner == original.runner
    assert reloaded.runner_args == original.runner_args
    assert reloaded.num_iterations == original.num_iterations
    assert reloaded.seed_count == original.seed_count
    assert reloaded.log_every == original.log_every
    assert Path(reloaded.output_dir) == Path(original.output_dir)


def test_run_config_model_validate_from_fixture_has_expected_shape() -> None:
    """The fixture tests use tiny_run.yaml — its schema must validate cleanly."""
    data = yaml.safe_load(FIXTURE.read_text())
    data["output_dir"] = "/tmp/fixture_check"
    cfg = RunConfig.model_validate(data)
    assert cfg.search_space == "scaffold"
    assert cfg.evaluator == "synthetic"
    assert cfg.grid.behavior_dims == 4
    assert cfg.runner == "serial"


# ---------------------------------------------------------------------------
# Meta-test: confirm the "Searcher never runs on invalid config" is load-bearing
# ---------------------------------------------------------------------------


def test_stats_on_invalid_grid_version_exits_one(tmp_path: Path) -> None:
    """stats command must reject grids with mismatched version (not silently pass)."""
    bad_grid = tmp_path / "bad.json"
    bad_grid.write_text(
        json.dumps(
            {
                "version": "999",
                "behavior_dims": 1,
                "resolution": 10,
                "elites": [],
            }
        )
    )
    result = CliRunner().invoke(main, ["stats", "--grid", str(bad_grid)])
    assert result.exit_code == 1


# ── P2 cleanup: schema tightening + from_yaml classmethod ─────────────────

def test_grid_config_resolution_rejects_zero_and_negative():
    """resolution=0 and resolution<0 must fail Pydantic validation."""
    with pytest.raises(ValidationError):
        GridConfig(behavior_dims=2, resolution=0)
    with pytest.raises(ValidationError):
        GridConfig(behavior_dims=2, resolution=-3)


def test_grid_config_resolution_accepts_positive():
    GridConfig(behavior_dims=2, resolution=1)
    GridConfig(behavior_dims=2, resolution=100)


def test_run_config_from_yaml_roundtrips_via_model_dump(tmp_path: Path):
    """Round-trip: dump a valid RunConfig to YAML, reload via from_yaml,
    objects compare equal."""
    original = RunConfig(
        search_space="scaffold",
        evaluator="synthetic",
        grid=GridConfig(behavior_dims=2, resolution=8,
                        behavior_bounds=[(0.0, 1.0), (0.0, 1.0)]),
        num_iterations=5,
        output_dir=tmp_path / "out",
    )
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(yaml.safe_dump(original.model_dump(mode="json")))

    reloaded = RunConfig.from_yaml(yaml_path)
    assert reloaded == original


def test_run_config_from_yaml_raises_on_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        RunConfig.from_yaml(tmp_path / "does-not-exist.yaml")


def test_run_config_from_yaml_raises_validation_error_on_bad_schema(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("search_space: scaffold\nnum_iterations: -1\n")
    with pytest.raises(ValidationError):
        RunConfig.from_yaml(bad)
