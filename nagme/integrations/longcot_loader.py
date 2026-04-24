"""LongCoT-Mini benchmark loader using the official `longcot` package verifier.

Wraps `longcot.load_questions()` + `longcot.verify()` (from
github.com/LongHorizonReasoning/longcot) into a
`nagme.integrations.scaffold_search.BenchmarkSpec`.

The official verifier runs domain-specific deterministic checkers (Sokoban
simulator, BlocksWorld validator, chess move legality, RDKit chemistry,
SymPy math) so we score correctness — not just `solution = X` format.

Reference baseline (vanilla Claude Sonnet 4.5 = 13/500 = 2.6%; dspy.RLM
scaffold = 227/500 = 45.4%, $621). Goal of MAP-Elites scaffold search:
beat 45.4% AND show the diverse archive solves problems the single
hand-designed scaffold doesn't.

Lazy-imports `longcot` so this module loads without it installed.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Module-level cache of question objects keyed by question_id, so the
# BenchmarkSpec.grade closure can dispatch back into longcot.verify
# without us having to embed the Question into the dict.
_QUESTION_CACHE: dict[str, Any] = {}


def _grade(response: str, gold: Any) -> bool:
    """Dispatch to the official longcot verifier. `gold` is the question_id."""
    import longcot

    q = _QUESTION_CACHE.get(str(gold))
    if q is None:
        logger.warning("question id %r not in cache — cannot verify", gold)
        return False
    try:
        return bool(longcot.verify(q, response))
    except Exception as exc:
        logger.warning("longcot.verify crashed on %s: %s", gold, exc)
        return False


def load_longcot_mini(
    num_problems: int | None = None,
    domain: str | None = None,
    difficulty: str = "easy",
    seed: int | None = None,
) -> Any:
    """Load LongCoT problems and wrap as a BenchmarkSpec scoring with the
    official verifier.

    Args:
        num_problems: cap. Default None = all problems in (domain, difficulty).
        domain: filter to one of {logic, math, cs, chemistry, chess}. None = all.
        difficulty: "easy" (= "Mini", 507 problems), "medium", or "hard".
        seed: shuffle seed for reproducible subsampling.

    Returns:
        nagme.integrations.scaffold_search.BenchmarkSpec
    """
    try:
        import longcot
    except ImportError as exc:
        raise ImportError(
            "longcot not installed; pip install git+https://github.com/LongHorizonReasoning/longcot.git"
        ) from exc

    from nagme.integrations.scaffold_search import BenchmarkSpec

    if domain:
        questions = list(longcot.load_questions(domain=domain, difficulty=difficulty))
    else:
        questions = []
        for d in longcot.list_domains():
            questions.extend(longcot.load_questions(domain=d, difficulty=difficulty))

    if seed is not None:
        import random as _r

        rng = _r.Random(seed)
        rng.shuffle(questions)
    if num_problems is not None:
        questions = questions[:num_problems]

    problems: list[dict[str, Any]] = []
    for q in questions:
        _QUESTION_CACHE[q.question_id] = q
        problems.append(
            {
                "id": q.question_id,
                "question": q.prompt,
                "category": q.domain,
                "gold": q.question_id,  # we look up the Question via cache for verification
                "difficulty": q.difficulty,
            }
        )

    logger.info(
        "loaded LongCoT %s: %d problems (domain=%s)", difficulty, len(problems), domain or "all"
    )
    return BenchmarkSpec(
        name=f"longcot-{difficulty}[{domain or 'all'}]", problems=problems, grade=_grade
    )


def category_summary(bench: Any) -> dict[str, int]:
    """Count problems per category — useful for archive diversity analysis."""
    from collections import Counter

    return dict(Counter(p["category"] for p in bench.problems))
