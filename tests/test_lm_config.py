"""Unit tests for nagme.integrations.lm_config."""

from __future__ import annotations

import pytest

dspy = pytest.importorskip("dspy")

from nagme.integrations import lm_config  # noqa: E402


def test_configure_qwen_raises_when_api_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="QWEN_API_KEY"):
        lm_config.configure_qwen()


def test_configure_qwen_reads_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QWEN_API_KEY", "sk-test-123")
    bundle = lm_config.configure_qwen()
    assert bundle.main is not None
    assert bundle.sub is None
    assert bundle.use_qwen_adapter is False


def test_configure_qwen_accepts_explicit_key() -> None:
    bundle = lm_config.configure_qwen(api_key="sk-explicit")
    assert bundle.main is not None


def test_configure_qwen_builds_sub_lm_when_requested() -> None:
    bundle = lm_config.configure_qwen(
        api_key="sk-x", sub_model=lm_config.MODEL_QWEN_3_CODER_NEXT
    )
    assert bundle.main is not None
    assert bundle.sub is not None


def test_configure_for_rlm_preset_has_sub_lm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QWEN_API_KEY", "sk-x")
    bundle = lm_config.configure_for_rlm()
    assert bundle.sub is not None


def test_configure_for_compilation_preset_has_no_sub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QWEN_API_KEY", "sk-x")
    bundle = lm_config.configure_for_compilation()
    assert bundle.sub is None


def test_lmbundle_configure_dspy_default_sets_global_lm() -> None:
    bundle = lm_config.configure_qwen(api_key="sk-x")
    bundle.configure_dspy_default()
    assert dspy.settings.lm is bundle.main
