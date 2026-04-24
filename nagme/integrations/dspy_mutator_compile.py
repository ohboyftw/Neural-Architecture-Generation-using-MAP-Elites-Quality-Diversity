"""Compile DSPyMutator with MIPROv2 against MAP-Elites search history (P4.2).

Skeleton — runnable once you have:
  * dspy installed and an LM configured (`dspy.settings.configure(lm=...)`)
  * A baseline MAP-Elites run that produced (parent, mutation, fitness_delta) tuples

Usage:
    from nagme.integrations.dspy_mutator_compile import build_trainset, compile_mutator

    trainset = build_trainset(history_jsonl_path="search_history.jsonl")
    compiled = compile_mutator(trainset)
    compiled.save("compiled_mutator.json")
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def build_trainset(history_jsonl_path: str | Path) -> list[Any]:
    """Read JSONL of {parent_genome, mutation, child_fitness, parent_fitness}.

    Returns dspy.Example instances suitable for MIPROv2.compile.
    """
    try:
        import dspy
    except ImportError as exc:
        raise ImportError("dspy not installed; pip install dspy-ai") from exc

    examples = []
    for line in Path(history_jsonl_path).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        ex = dspy.Example(
            parent_genome_json=json.dumps(rec["parent_genome"]),
            archive_summary=rec.get("archive_summary", ""),
            recent_history=json.dumps(rec.get("recent_history", [])),
            proposal=json.dumps(
                {
                    "field_name": rec["mutation"]["field"],
                    "new_value": rec["mutation"]["value"],
                    "rationale": rec.get("rationale", ""),
                }
            ),
        ).with_inputs("parent_genome_json", "archive_summary", "recent_history")
        examples.append(ex)
    logger.info("built %d training examples", len(examples))
    return examples


def fitness_delta_metric(example: Any, prediction: Any, trace: Any | None = None) -> float:
    """Metric: did the proposed field appear in a fitness-improving mutation?"""
    try:
        proposed = json.loads(prediction.proposal)
        gold = json.loads(example.proposal)
        return 1.0 if proposed.get("field_name") == gold.get("field_name") else 0.0
    except (json.JSONDecodeError, AttributeError):
        return 0.0


def compile_mutator(trainset: list[Any], num_candidates: int = 10) -> Any:
    """Run MIPROv2 over a DSPyMutator's underlying ChainOfThought."""
    try:
        import dspy
        from dspy.teleprompt import MIPROv2
    except ImportError as exc:
        raise ImportError("dspy not installed; pip install dspy-ai") from exc

    from nagme.integrations.dspy_mutator import MutationProposal  # noqa: F401  (schema reference)

    # Reuse the same signature DSPyMutator uses
    class ProposeMutation(dspy.Signature):
        parent_genome_json: str = dspy.InputField()
        genome_schema: str = dspy.InputField()
        archive_summary: str = dspy.InputField()
        recent_history: str = dspy.InputField()
        proposal: str = dspy.OutputField()

    student = dspy.ChainOfThought(ProposeMutation)
    optimizer = MIPROv2(metric=fitness_delta_metric, num_candidates=num_candidates)
    return optimizer.compile(student, trainset=trainset)


if __name__ == "__main__":  # pragma: no cover
    import sys

    if len(sys.argv) < 3:
        print(
            "usage: python -m nagme.integrations.dspy_mutator_compile <history.jsonl> <output.json>"
        )
        sys.exit(1)
    trainset = build_trainset(sys.argv[1])
    compiled = compile_mutator(trainset)
    compiled.save(sys.argv[2])
    print(f"compiled mutator saved to {sys.argv[2]}")
