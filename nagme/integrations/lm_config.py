"""Centralized LM configuration for DSPy integrations (P4.2, P4.3, P4.4).

Wires Qwen / GLM / Kimi / MiniMax models into DSPy via LiteLLM's OpenAI-compatible
mode against Alibaba Cloud's Coding Plan endpoint. Verified live against
coding-intl.dashscope.aliyuncs.com on 2026-04-19.

Set QWEN_API_KEY in the environment before calling configure_qwen().

PowerShell:
    $env:QWEN_API_KEY = "sk-..."
    py examples/openmythos_search.py
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


# Alibaba Cloud Coding Plan endpoint. The standard DashScope URLs (compatible-mode
# /v1) reject coding-plan keys with 401; this dedicated subdomain accepts them.
CODING_BASE_INTL = "https://coding-intl.dashscope.aliyuncs.com/v1"
CODING_BASE_CN = "https://coding.dashscope.aliyuncs.com/v1"  # untested; mirror of intl

# Models available on the Coding Plan (per Alibaba Cloud console, 2026-04-19).
# LiteLLM routes these via the openai/ provider since the endpoint is OpenAI-compatible.
# --- Qwen (first-party) ---
MODEL_QWEN_3_6_PLUS = "openai/qwen3.6-plus"          # general orchestrator, deep-thinking + vision
MODEL_QWEN_3_5_PLUS = "openai/qwen3.5-plus"          # prior gen, deep-thinking + vision
MODEL_QWEN_3_MAX = "openai/qwen3-max-2026-01-23"     # top tier, no vision
MODEL_QWEN_3_CODER_PLUS = "openai/qwen3-coder-plus"  # primary coder
MODEL_QWEN_3_CODER_NEXT = "openai/qwen3-coder-next"  # lighter coder, faster inner loop
# --- Third-party on same plan (handy for council / cross-model verification) ---
MODEL_GLM_5 = "openai/glm-5"
MODEL_GLM_4_7 = "openai/glm-4.7"
MODEL_KIMI_K2_5 = "openai/kimi-k2.5"
MODEL_MINIMAX_M2_5 = "openai/MiniMax-M2.5"


@dataclass(frozen=True)
class LMBundle:
    """A configured pair of LMs for DSPy use."""

    main: Any  # dspy.LM — Predict, ChainOfThought, RLM top-level
    sub: Any | None = None  # dspy.LM — RLM recursive sub-calls
    use_qwen_adapter: bool = False  # disabled by default (2026-04-20)

    def configure_dspy_default(self) -> None:
        """Set self.main as the global dspy.settings.lm.

        ⚠ `use_qwen_adapter` defaults to False after benchmarking on the demo
        scaffold task showed the adapter cuts solve rate from 0.86 → 0.00.
        The adapter is purpose-built for tool-calling outputs; for plain
        text/CoT scaffolds it normalizes the response in ways that strip
        the literal `solution = X` line our grader needs.

        Enable it ONLY when scaffolds use tools (dspy.RLM with REPL,
        dspy.ReAct, etc.) and the grader can parse the adapter's output.
        """
        import dspy
        kwargs: dict[str, Any] = {"lm": self.main}
        if self.use_qwen_adapter:
            try:
                from dspy_qwen_adapter import QwenAdapter
                kwargs["adapter"] = QwenAdapter()
                logger.info("dspy adapter: QwenAdapter (Qwen-native message formatting)")
            except ImportError:
                logger.warning("dspy-qwen-adapter not installed; using default adapter")
        dspy.settings.configure(**kwargs)


def configure_qwen(
    main_model: str = MODEL_QWEN_3_6_PLUS,
    sub_model: str | None = None,
    api_base: str = CODING_BASE_INTL,
    max_tokens: int = 4096,
    temperature: float = 0.7,
    api_key: str | None = None,
) -> LMBundle:
    """Build a LMBundle backed by Alibaba Coding Plan models.

    Args:
        main_model: orchestrator model id. Default qwen3.6-plus.
        sub_model: cheaper model for RLM recursive calls. None → reuse main.
        api_base: Coding Plan endpoint. Default international subdomain.
        max_tokens: per-call cap.
        temperature: sampling temperature.
        api_key: explicit key; defaults to QWEN_API_KEY env var.

    Returns:
        LMBundle for DSPyMutator(lm=bundle.main) / PaperSeeder(lm=bundle.sub or bundle.main).

    Raises:
        ImportError: dspy not installed.
        RuntimeError: no API key available.
    """
    try:
        import dspy
    except ImportError as exc:
        raise ImportError("dspy not installed; pip install dspy-ai") from exc

    key = api_key or os.environ.get("QWEN_API_KEY")
    if not key:
        raise RuntimeError(
            "QWEN_API_KEY not set; in PowerShell: $env:QWEN_API_KEY = '...'"
        )

    kwargs = {
        "api_key": key, "api_base": api_base,
        "max_tokens": max_tokens, "temperature": temperature, "cache": True,
    }
    main_lm = dspy.LM(main_model, **kwargs)
    sub_lm = dspy.LM(sub_model, **kwargs) if sub_model else None
    logger.info("configured Coding-Plan LMs: main=%s sub=%s base=%s",
                main_model, sub_model or "(same as main)", api_base)
    return LMBundle(main=main_lm, sub=sub_lm)


def configure_for_compilation() -> LMBundle:
    """Preset for P4.2 — MIPROv2 compilation. qwen3-coder-plus.

    Coder model emits stricter JSON-schema'd prompt rewrites than the general
    orchestrator. No sub_lm needed (MIPROv2 is single-model compilation).
    """
    return configure_qwen(main_model=MODEL_QWEN_3_CODER_PLUS, sub_model=None)


def configure_for_rlm() -> LMBundle:
    """Preset for P4.3 / P4.4 — RLM with coder sub_lm.

    qwen3.6-plus orchestrates the high-level extraction (deep-thinking helps
    when planning what to look for in the paper); qwen3-coder-next handles the
    recursive sub-calls that write Python for the RLM sandbox. The coder
    model on the inner loop matters more than cost — sandbox execution
    failures waste the whole call budget.
    """
    return configure_qwen(main_model=MODEL_QWEN_3_6_PLUS, sub_model=MODEL_QWEN_3_CODER_NEXT)


def configure_for_mutation() -> LMBundle:
    """Preset for online LM-guided mutation. qwen3-coder-next — fast coder for the inner loop."""
    return configure_qwen(main_model=MODEL_QWEN_3_CODER_NEXT, sub_model=None,
                          temperature=0.9, max_tokens=1024)
