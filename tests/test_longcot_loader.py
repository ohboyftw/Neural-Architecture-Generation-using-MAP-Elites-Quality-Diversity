"""Unit tests for nagme.integrations.longcot_loader."""

from __future__ import annotations

import sys
import types

import pytest

from nagme.integrations import longcot_loader


def test_load_longcot_mini_raises_when_longcot_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "longcot", None)
    with pytest.raises(ImportError, match="longcot not installed"):
        longcot_loader.load_longcot_mini(num_problems=1)


def _install_fake_longcot(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    class _Q:
        def __init__(self, qid: str, domain: str, difficulty: str) -> None:
            self.question_id = qid
            self.prompt = f"solve {qid}"
            self.domain = domain
            self.difficulty = difficulty

    questions = [
        _Q("q1", "math", "easy"),
        _Q("q2", "logic", "easy"),
    ]

    fake = types.ModuleType("longcot")
    fake.load_questions = lambda domain=None, difficulty="easy": [
        q for q in questions if (domain is None or q.domain == domain)
    ]
    fake.list_domains = lambda: ["math", "logic"]
    fake.verify = lambda q, response: response.strip() == f"correct-{q.question_id}"
    monkeypatch.setitem(sys.modules, "longcot", fake)
    return fake


def test_load_and_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_longcot(monkeypatch)
    bench = longcot_loader.load_longcot_mini(difficulty="easy")
    assert bench.name.startswith("longcot-easy")
    ids = [p["id"] for p in bench.problems]
    assert ids == ["q1", "q2"]
    # grade callback dispatches through the cached Question
    assert bench.grade("correct-q1", "q1") is True
    assert bench.grade("wrong", "q1") is False


def test_category_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_longcot(monkeypatch)
    bench = longcot_loader.load_longcot_mini(difficulty="easy")
    summary = longcot_loader.category_summary(bench)
    assert summary == {"math": 1, "logic": 1}


def test_grade_returns_false_for_unknown_question_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_longcot(monkeypatch)
    longcot_loader.load_longcot_mini(difficulty="easy")
    assert longcot_loader._grade("any", "nonexistent-id") is False


def test_grade_swallows_verifier_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_fake_longcot(monkeypatch)

    def _broken(q, response):  # noqa: ARG001
        raise RuntimeError("verifier blew up")

    fake.verify = _broken
    longcot_loader.load_longcot_mini(difficulty="easy")
    assert longcot_loader._grade("any", "q1") is False


def test_num_problems_caps_and_seed_is_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_longcot(monkeypatch)
    bench_a = longcot_loader.load_longcot_mini(num_problems=1, seed=7)
    bench_b = longcot_loader.load_longcot_mini(num_problems=1, seed=7)
    assert len(bench_a.problems) == 1
    assert [p["id"] for p in bench_a.problems] == [p["id"] for p in bench_b.problems]
