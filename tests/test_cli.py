"""Tests for the nagme CLI (click-based)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from nagme.cli import main
from nagme.configs.schema import RunConfig


FIXTURE = Path(__file__).parent / "fixtures" / "tiny_run.yaml"


def _write_config(tmp_path: Path, **overrides) -> Path:
    data = yaml.safe_load(FIXTURE.read_text())
    data["output_dir"] = str(tmp_path / "out")
    data.update(overrides)
    cfg = tmp_path / "run.yaml"
    cfg.write_text(yaml.safe_dump(data))
    return cfg


def test_run_config_validates() -> None:
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["output_dir"] = "/tmp/foo"
    cfg = RunConfig.model_validate(raw)
    assert cfg.num_iterations == 10
    assert cfg.grid.behavior_dims == 4
    assert cfg.runner == "serial"


def test_run_command_completes_and_writes_grid(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "--config", str(cfg_path)])

    assert result.exit_code == 0, result.output
    grid_path = tmp_path / "out" / "grid.json"
    assert grid_path.exists()
    data = json.loads(grid_path.read_text())
    assert data["version"] == "1"
    assert data["behavior_dims"] == 4


def test_invalid_yaml_exits_1(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("search_space: scaffold\nnum_iterations: not-a-number\n")

    runner = CliRunner()
    result = runner.invoke(main, ["run", "--config", str(bad)])
    assert result.exit_code == 1


def test_missing_config_exits_nonzero(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["run", "--config", str(tmp_path / "missing.yaml")])
    assert result.exit_code != 0


def test_resume_continues_iteration_count(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, num_iterations=5, seed_count=3)

    runner = CliRunner()
    r1 = runner.invoke(main, ["run", "--config", str(cfg_path)])
    assert r1.exit_code == 0, r1.output
    grid_path = tmp_path / "out" / "grid.json"
    data_before = json.loads(grid_path.read_text())
    evals_before = data_before["stats"]["total_evaluations"]
    assert evals_before > 0

    # Resume with 5 more iterations.
    r2 = runner.invoke(
        main,
        ["run", "--config", str(cfg_path), "--resume", str(grid_path)],
    )
    assert r2.exit_code == 0, r2.output
    data_after = json.loads(grid_path.read_text())
    assert data_after["stats"]["total_evaluations"] >= evals_before + 1


def test_stats_prints_summary(tmp_path: Path) -> None:
    # Produce a grid first.
    cfg_path = _write_config(tmp_path)
    runner = CliRunner()
    r1 = runner.invoke(main, ["run", "--config", str(cfg_path)])
    assert r1.exit_code == 0
    grid_path = tmp_path / "out" / "grid.json"

    r2 = runner.invoke(main, ["stats", "--grid", str(grid_path)])
    assert r2.exit_code == 0, r2.output
    out = r2.output
    assert "num_elites" in out
    assert "coverage" in out
    assert "qd_score" in out


def test_bridge_archive_missing_module_reports_error(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["bridge-archive", "--from", str(tmp_path / "g.json"), "--to", str(tmp_path / "b.sqlite")],
    )
    # Either exit 1 (module missing) or graceful error in output.
    # Since nagme.archive_bridge does not yet exist (Stream D), expect exit 1.
    assert result.exit_code == 1
    # Must not be a bare traceback.
    assert "Traceback" not in result.output or "archive_bridge" in result.output


def test_sigint_writes_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a KeyboardInterrupt mid-run and verify checkpoint exists."""
    import nagme.cli as cli_mod

    cfg_path = _write_config(tmp_path, num_iterations=1000)

    call_count = {"n": 0}

    def fake_step(self):  # type: ignore[no-untyped-def]
        call_count["n"] += 1
        if call_count["n"] > 3:
            raise KeyboardInterrupt
        return {"improved": False}

    from nagme.mapelites import Searcher
    monkeypatch.setattr(Searcher, "step", fake_step)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "--config", str(cfg_path)])
    # SIGINT exit code is 130 per the spec.
    assert result.exit_code == 130, result.output
    grid_path = tmp_path / "out" / "grid.json"
    assert grid_path.exists()
