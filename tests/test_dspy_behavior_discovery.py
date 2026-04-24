"""Unit tests for nagme.integrations.dspy_behavior_discovery."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

dspy = pytest.importorskip("dspy")

from nagme.integrations.dspy_behavior_discovery import (  # noqa: E402
    BehaviorDimSpec,
    BehaviorSpaceDiscoverer,
    _lenient_json_parse,
    make_behavior_fn_from_specs,
)
from nagme.integrations.openmythos import MythosGenome  # noqa: E402


def _valid_specs_json() -> str:
    return json.dumps(
        [
            {
                "name": "depth",
                "operator": "normalize",
                "expression": "prelude_layers",
                "params": {"lo": 1, "hi": 8},
                "description": "prelude depth",
            },
            {
                "name": "experts_ratio",
                "operator": "normalize",
                "expression": "n_experts_per_tok / n_experts",
                "params": {"lo": 0.0, "hi": 1.0},
                "description": "activation ratio",
            },
        ]
    )


def _discoverer_with_response(raw: str) -> BehaviorSpaceDiscoverer:
    d = BehaviorSpaceDiscoverer(max_dims=5)
    d._rlm = MagicMock(return_value=MagicMock(specs=raw))
    return d


def test_discovers_behavior_dims_from_rlm_output() -> None:
    d = _discoverer_with_response(_valid_specs_json())
    specs = d.discover("source code", [MythosGenome.default().to_dict()])
    assert len(specs) == 2
    assert {s.name for s in specs} == {"depth", "experts_ratio"}
    fn = make_behavior_fn_from_specs(specs)
    out = fn(MythosGenome.default())
    assert len(out) == 2
    assert all(0.0 <= x <= 1.0 for x in out)


def test_falls_back_to_empty_on_parse_failure() -> None:
    d = _discoverer_with_response("not-json-and-not-python")
    assert d.discover("src", [{}]) == []


def test_accepts_specs_wrapped_in_dict() -> None:
    wrapped = json.dumps({"specs": json.loads(_valid_specs_json())})
    d = _discoverer_with_response(wrapped)
    specs = d.discover("src", [MythosGenome.default().to_dict()])
    assert len(specs) == 2


def test_drops_invalid_individual_entries() -> None:
    mixed = json.dumps(
        [
            {"name": "ok", "operator": "normalize", "expression": "prelude_layers",
             "params": {"lo": 1, "hi": 8}},
            {"name": "bad", "operator": "normalize"},  # no field_path/expression
        ]
    )
    d = _discoverer_with_response(mixed)
    specs = d.discover("src", [MythosGenome.default().to_dict()])
    assert len(specs) == 1
    assert specs[0].name == "ok"


def test_rejects_unknown_operator_in_compile() -> None:
    bad_spec = BehaviorDimSpec(name="x", operator="rm_rf", field_path="prelude_layers")
    with pytest.raises(ValueError):
        make_behavior_fn_from_specs([bad_spec])


def test_lenient_parse_strips_markdown_fence() -> None:
    raw = "```json\n[{\"a\": 1}]\n```"
    assert _lenient_json_parse(raw) == [{"a": 1}]


def test_lenient_parse_accepts_python_literal() -> None:
    assert _lenient_json_parse("[{'a': 1}]") == [{"a": 1}]


def test_behavior_fn_uses_zero_fallback_on_missing_field() -> None:
    spec = BehaviorDimSpec(
        name="missing", operator="normalize", field_path="does_not_exist",
        params={"lo": 0, "hi": 1},
    )
    fn = make_behavior_fn_from_specs([spec])
    out = fn(MythosGenome.default())
    assert out == (0.0,)
