"""Pydantic schema for nagme run configurations (YAML-loaded)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class GridConfig(BaseModel):
    behavior_dims: int = Field(ge=1)
    resolution: int = 10
    behavior_bounds: list[tuple[float, float]] | None = None


class RunConfig(BaseModel):
    search_space: Literal["nagme_native", "openmythos", "nb201", "scaffold"] | str
    evaluator: Literal["synthetic", "cached", "spectral_proxy"] | str
    evaluator_args: dict[str, Any] = Field(default_factory=dict)
    grid: GridConfig
    runner: Literal["serial", "process_pool", "modal"] = "serial"
    runner_args: dict[str, Any] = Field(default_factory=dict)
    num_iterations: int = Field(ge=0)
    seed_count: int = 10
    log_every: int = 10
    output_dir: Path
    resume_from: Path | None = None
