"""Pydantic schema for nagme run configurations (YAML-loaded).

`search_space` and `evaluator` accept either a known Literal or an arbitrary
string. The string form is reserved for dotted import paths
(e.g. `"mypkg.custom:my_space"`) that the CLI dispatch resolves. Plain
unknown bare strings will pass schema validation but fail at dispatch time
in `nagme/cli.py` — by design, to keep the extension surface open without
requiring schema updates for every third-party integration.
"""

from __future__ import annotations

import yaml
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class GridConfig(BaseModel):
    behavior_dims: int = Field(ge=1)
    resolution: int = Field(default=10, ge=1)
    behavior_bounds: list[tuple[float, float]] | None = None


class RunConfig(BaseModel):
    search_space: Literal["nagme_native", "openmythos", "nb201", "scaffold"] | str
    evaluator: Literal["synthetic", "cached", "spectral_proxy"] | str
    evaluator_args: dict[str, Any] = Field(default_factory=dict)
    grid: GridConfig
    runner: Literal["serial", "process_pool", "modal"] = "serial"
    runner_args: dict[str, Any] = Field(default_factory=dict)
    num_iterations: int = Field(ge=0)
    seed_count: int = Field(default=10, ge=0)
    log_every: int = Field(default=10, ge=0)
    output_dir: Path
    resume_from: Path | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunConfig":
        """Load and validate a RunConfig from a YAML file.

        Raises `pydantic.ValidationError` on schema violation; `FileNotFoundError`
        if the path doesn't exist; `yaml.YAMLError` on malformed YAML.
        """
        data = yaml.safe_load(Path(path).read_text())
        return cls.model_validate(data)
