"""LM-guided mutation operator using dspy.ChainOfThought (Goal 4b).

Boundary B7 (DESIGN.md). Wraps an LLM call as a Mutator, falling back to a
random mutator on validation failure. Compile with MIPROv2 against historical
(parent, mutation, fitness_delta) tuples to learn what mutations help in your
specific search space.

Currently supports Pydantic BaseModel genomes (via model_copy). For non-Pydantic
genomes, pass `apply_update_fn=callable(genome, field, value) -> genome`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from nagme.core import Mutator

logger = logging.getLogger(__name__)

G = TypeVar("G", bound=BaseModel)


class MutationProposal(BaseModel):
    """Strict schema for what the LM is allowed to propose at boundary B7."""

    field_name: str
    new_value: Any
    rationale: str = ""


class DSPyMutator(Generic[G]):
    """LM-driven Mutator. Falls back to wrapped random mutator on any failure."""

    def __init__(
        self,
        genome_cls: type[G],
        fallback: Mutator[G],
        lm: Any = None,
        max_history: int = 8,
        apply_update_fn: Callable[[G, str, Any], G] | None = None,
    ):
        try:
            import dspy
        except ImportError as exc:
            raise ImportError("dspy not installed; pip install dspy-ai") from exc

        self.genome_cls = genome_cls
        self.fallback = fallback
        self.max_history = max_history
        self.history: list[dict[str, Any]] = []
        self._apply = apply_update_fn or self._default_apply

        schema = json.dumps(genome_cls.model_json_schema(), indent=2)

        class ProposeMutation(dspy.Signature):
            """Propose a single-field mutation that fills sparse archive cells or improves fitness.

            The output `proposal` must be a JSON object {field_name, new_value, rationale}.
            field_name MUST be a top-level field of the genome schema.
            new_value MUST satisfy that field's constraints.
            """

            parent_genome_json: str = dspy.InputField(desc="parent genome as JSON")
            genome_schema: str = dspy.InputField(desc="JSON schema of allowed fields")
            archive_summary: str = dspy.InputField(desc="text summary of empty behavior cells")
            recent_history: str = dspy.InputField(desc="recent (mutation, fitness_delta) pairs")
            proposal: str = dspy.OutputField(desc="JSON: {field_name, new_value, rationale}")

        self._signature = ProposeMutation
        self._predict = (
            dspy.ChainOfThought(ProposeMutation, lm=lm)
            if lm
            else dspy.ChainOfThought(ProposeMutation)
        )
        self._schema_str = schema

    def mutate(self, genome: G, archive_summary: str = "") -> G:
        try:
            prediction = self._predict(
                parent_genome_json=genome.model_dump_json(),
                genome_schema=self._schema_str,
                archive_summary=archive_summary,
                recent_history=json.dumps(self.history[-self.max_history :]),
            )
            proposal = MutationProposal.model_validate_json(prediction.proposal)
        except (ValidationError, json.JSONDecodeError, AttributeError) as exc:
            logger.warning("DSPyMutator: proposal parse failed (%s) — falling back", exc)
            return self.fallback.mutate(genome)

        if proposal.field_name not in self.genome_cls.model_fields:
            logger.warning("DSPyMutator: unknown field %r — falling back", proposal.field_name)
            return self.fallback.mutate(genome)

        try:
            return self._apply(genome, proposal.field_name, proposal.new_value)
        except (ValidationError, ValueError) as exc:
            logger.warning("DSPyMutator: invalid update (%s) — falling back", exc)
            return self.fallback.mutate(genome)

    def record_outcome(self, mutation_field: str, fitness_delta: float) -> None:
        """Append one history entry. Used as MIPROv2 training signal."""
        self.history.append({"field": mutation_field, "delta": fitness_delta})
        if len(self.history) > self.max_history * 4:
            self.history = self.history[-self.max_history :]

    @staticmethod
    def _default_apply(genome: G, field: str, value: Any) -> G:
        """Pydantic update via model_copy + re-validation.

        model_copy(update=...) trusts the new value by default — it does NOT
        run field validators. Force re-validation so out-of-range LM proposals
        raise ValidationError (and the caller falls back to the random mutator).
        """
        candidate = genome.model_copy(update={field: value})
        return type(genome).model_validate(candidate.model_dump())
