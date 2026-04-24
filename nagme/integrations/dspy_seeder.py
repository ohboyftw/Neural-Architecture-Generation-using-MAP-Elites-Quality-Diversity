"""dspy.RLM-based literature → genome seeder (Goal 4c-i).

Boundary B8 (DESIGN.md). Hands a paper PDF text to dspy.RLM, which uses a
Python sandbox + recursive sub-LM calls to extract architecture descriptions
that fit the target search space. Output is a list of valid genomes that can
seed the MAP-Elites archive with literature-known good points.

Why RLM (not Predict): papers are 20+ pages, architecture details are scattered
across tables / appendix / ablations. RLM's sandbox lets the LM iterate.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

G = TypeVar("G", bound=BaseModel)


class SeededGenome(BaseModel):
    """One genome emitted by the RLM, with its source citation."""

    genome: dict[str, Any]
    citation: str = ""
    confidence: float = 1.0


class PaperSeeder(Generic[G]):
    """Wraps dspy.RLM to extract genomes from research papers."""

    def __init__(
        self,
        genome_cls: type[G],
        max_iterations: int = 15,
        lm: Any = None,
    ):
        try:
            import dspy
        except ImportError as exc:
            raise ImportError("dspy not installed; pip install dspy-ai") from exc

        self.genome_cls = genome_cls
        self._schema_str = json.dumps(genome_cls.model_json_schema(), indent=2)

        class ExtractGenomesFromPaper(dspy.Signature):
            """Extract architecture genomes from a research paper.

            Output must be a JSON list of {"genome": {...}, "citation": "...", "confidence": float}.
            Each genome dict must validate against the provided schema.
            Skip architectures whose fields lie outside the schema's constraints.
            """

            paper_text: str = dspy.InputField(desc="full paper text")
            search_space_schema: str = dspy.InputField(desc="JSON schema for valid genomes")
            extracted: str = dspy.OutputField(
                desc="JSON list of {genome, citation, confidence} objects"
            )

        self._signature = ExtractGenomesFromPaper
        rlm_kwargs = {"max_iterations": max_iterations}
        if lm is not None:
            rlm_kwargs["sub_lm"] = lm
        self._rlm = dspy.RLM(ExtractGenomesFromPaper, **rlm_kwargs)

    def extract(self, paper_text: str) -> list[G]:
        """Return validated genomes from one paper. Invalid entries are dropped."""
        try:
            prediction = self._rlm(
                paper_text=paper_text,
                search_space_schema=self._schema_str,
            )
            raw_list = json.loads(prediction.extracted)
        except (json.JSONDecodeError, AttributeError) as exc:
            logger.warning("PaperSeeder: RLM output parse failed: %s", exc)
            return []

        genomes: list[G] = []
        for raw in raw_list:
            try:
                seeded = SeededGenome.model_validate(raw)
                genome = self.genome_cls.model_validate(seeded.genome)
                genomes.append(genome)
            except (ValidationError, KeyError) as exc:
                logger.warning("PaperSeeder: skipping invalid genome (%s): %s", exc, raw)
                continue
        logger.info("PaperSeeder: extracted %d valid genomes", len(genomes))
        return genomes

    def seed_archive(self, paper_texts: list[str]) -> list[G]:
        """Convenience: extract from multiple papers, dedupe by arch_id if available."""
        all_genomes: list[G] = []
        seen_ids: set[str] = set()
        for paper in paper_texts:
            for g in self.extract(paper):
                gid = getattr(g, "arch_id", None) or json.dumps(
                    g.model_dump(mode="json"), sort_keys=True
                )
                if gid not in seen_ids:
                    seen_ids.add(gid)
                    all_genomes.append(g)
        return all_genomes
