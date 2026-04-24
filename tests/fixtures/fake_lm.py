"""Deterministic stand-in for a dspy.LM used across LM-layer tests."""

from __future__ import annotations

from typing import Any


class FakeLM:
    """Deterministic stand-in for a DSPy LM.

    Accepts a list of responses (strings or Exception instances). Calls pop
    off the front; when one response remains it is reused for subsequent
    calls. Exceptions re-raise on call to let callers test failure paths.
    """

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.call_log: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []

    def __call__(self, prompt: str = "", **kwargs: Any) -> list[str]:
        self.call_log.append({"prompt": prompt, "kwargs": kwargs})
        self.history.append({"prompt": prompt, "kwargs": kwargs})
        if not self._responses:
            return [""]
        response = (
            self._responses[0]
            if len(self._responses) == 1
            else self._responses.pop(0)
        )
        if isinstance(response, Exception):
            raise response
        return [response]

    def basic_request(self, prompt: str, **kwargs: Any) -> dict:
        return {"choices": [{"text": self(prompt, **kwargs)[0]}]}
