"""ModalRunner — remote parallel evaluation via Modal Function.map."""

from __future__ import annotations

import logging

from nagme.core import Evaluator, FitnessResult

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 600


class ModalRunner:
    """Parallel evaluation via Modal Function.map.

    Lazy-imports `modal`; raises ImportError with install hint if missing.
    """

    def __init__(
        self,
        modal_function=None,
        timeout_s: int = DEFAULT_TIMEOUT_S,
    ) -> None:
        try:
            import modal  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "ModalRunner requires the 'modal' package. "
                "Install with: pip install 'nagme[modal]'"
            ) from exc
        self._modal_function = modal_function
        self._timeout_s = timeout_s

    def evaluate_batch(
        self, genomes: list, evaluator: Evaluator
    ) -> list[FitnessResult]:
        if not genomes:
            return []
        if self._modal_function is None:
            raise RuntimeError(
                "ModalRunner.evaluate_batch requires a configured modal_function"
            )

        n = len(genomes)
        results: list[FitnessResult] = []
        try:
            for out in self._modal_function.map(
                [(g, evaluator) for g in genomes],
                return_exceptions=True,
            ):
                if isinstance(out, BaseException):
                    results.append(
                        FitnessResult(
                            score=float("-inf"),
                            error=f"modal call raised: {out!r}",
                        )
                    )
                else:
                    results.append(out)
        except Exception as exc:
            logger.warning("modal map failed: %r", exc)
            while len(results) < n:
                results.append(
                    FitnessResult(
                        score=float("-inf"),
                        error=f"modal map failed: {exc!r}",
                    )
                )
        return results[:n]
