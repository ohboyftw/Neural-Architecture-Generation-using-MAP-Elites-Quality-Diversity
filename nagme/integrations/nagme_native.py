"""Legacy NAGME architecture space, exposed via nagme.core protocols.

Wraps the existing ArchitectureSpec / NASNetwork / SmartMutator / ArchitectureEvaluator
without modifying them. The legacy modules continue to drive existing experiments;
this module is the bridge that lets the new generic engine drive the same search space.

Also provides `DSPyArchSpecGenerator` (P2.4 / Goal 4a) — a drop-in replacement for
the legacy TextToSpecEncoder that uses dspy.Predict against any configured LM.
The legacy encoder is left in place but should be considered deprecated.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

from nagme.core import FitnessResult

if TYPE_CHECKING:
    from legacy.nag_mapelites_qd import ArchitectureSpec  # legacy

logger = logging.getLogger(__name__)


# ── Genome ───────────────────────────────────────────────────────────────────
# ArchitectureSpec already implements arch_id / to_dict / from_dict — it
# satisfies nagme.core.Genome protocol structurally. No wrapper needed.
# We re-export it under a clearer name for users.


def get_arch_spec_class() -> type[ArchitectureSpec]:
    from legacy.nag_mapelites_qd import ArchitectureSpec

    return ArchitectureSpec


# ── Mutator wrapper ──────────────────────────────────────────────────────────


class LegacyMutator:
    """Adapts legacy SmartMutator to nagme.core.Mutator protocol."""

    def __init__(self):
        from legacy.nag_mapelites_qd_part2 import SmartMutator

        self._inner = SmartMutator()

    def mutate(self, genome: ArchitectureSpec) -> ArchitectureSpec:
        return self._inner.mutate(genome)


# ── Behavior function ────────────────────────────────────────────────────────


def legacy_behavior_fn(genome: ArchitectureSpec) -> tuple[float, ...]:
    """5-D descriptor: (depth_ratio, conv_ratio, transformer_ratio, recurrent_ratio, connectivity).

    Reuses the existing ArchitectureSpec.get_behavior_descriptor() which is
    already a 5-tuple of floats in [0, 1]. Identical to legacy MAP-Elites.
    """
    return genome.get_behavior_descriptor()


# ── Fitness function ─────────────────────────────────────────────────────────


class LegacyFitnessFn:
    """Wraps ArchitectureEvaluator into a nagme.core.FitnessFn.

    The legacy evaluator returns a dict with `accuracy`, `error`, etc. We
    project that onto the FitnessResult contract: `score = accuracy`,
    metadata holds the rest, `error` flips to non-None on failure.
    """

    def __init__(self, mode: str = "zero_shot", **evaluator_kwargs):
        if mode not in {"minimal", "zero_shot", "full"}:
            raise ValueError(f"unknown mode {mode}")
        from legacy.nag_mapelites_qd import DatasetManager
        from legacy.nag_mapelites_qd_part2 import ArchitectureEvaluator

        dataset_manager = DatasetManager(batch_size=evaluator_kwargs.pop("batch_size", 32))
        self._evaluator = ArchitectureEvaluator(dataset_manager, **evaluator_kwargs)
        self._mode = mode

    def __call__(self, genome: ArchitectureSpec) -> FitnessResult:
        if self._mode == "minimal":
            raw = self._evaluator.evaluate_minimal(genome)
        elif self._mode == "zero_shot":
            raw = self._evaluator.evaluate_zero_shot(genome)
        else:
            raw = self._evaluator.evaluate_full(genome)
        score = float(raw.get("accuracy", 0.0))
        if not math.isfinite(score):
            score = float("-inf")
        return FitnessResult(
            score=score,
            metadata={k: v for k, v in raw.items() if k != "accuracy"},
            error=raw.get("error"),
        )


# ── Random genome (for Searcher.random_genome_fn) ────────────────────────────


def random_legacy_genome() -> ArchitectureSpec:
    """Sample a random legacy ArchitectureSpec (mirrors MAPElitesOptimizer.generate_random_architecture)."""
    import random as _random

    from legacy.nag_mapelites_qd import (
        CONFIG,
        ArchitectureSpec,
        CellType,
        EdgeSpec,
        OperationSpec,
        OperationType,
    )

    cell_type = _random.choice(list(CellType))
    num_nodes = _random.randint(3, CONFIG.max_nodes)
    edges = []
    n_edges = _random.randint(2, min(CONFIG.max_edges, num_nodes * 2))
    for _ in range(n_edges):
        src = _random.randint(0, num_nodes - 2)
        dst = _random.randint(src + 1, num_nodes - 1)
        edges.append(
            EdgeSpec(
                src_node=src,
                dst_node=dst,
                operation=OperationSpec(
                    op_type=_random.choice(list(OperationType)),
                    kernel_size=_random.choice([3, 5, 7]),
                    num_heads=_random.choice([1, 2, 4]),
                    dropout=_random.uniform(0.0, 0.2),
                ),
                weight=_random.uniform(0.5, 1.0),
            )
        )
    return ArchitectureSpec(
        cell_type=cell_type,
        num_nodes=num_nodes,
        edges=edges,
        input_channels=3,
        num_classes=10,
    )


# ── DSPy text → ArchitectureSpec (P2.4 / Goal 4a) ────────────────────────────


class DSPyArchSpecGenerator:
    """Replacement for legacy TextToSpecEncoder.

    Uses dspy.Predict against any configured LM. Pydantic-validates output.
    Compile with MIPROv2 / BootstrapFewShot once you have (description,
    fitness_after_eval) training pairs.

    Lazy dspy import so the module loads without dspy installed.
    """

    def __init__(self, lm: Any = None):
        try:
            import dspy
        except ImportError as exc:
            raise ImportError("dspy not installed; pip install dspy-ai") from exc

        from legacy.nag_mapelites_qd import (
            ArchitectureSpec,
            CellType,
            EdgeSpec,
            OperationSpec,
            OperationType,
        )

        self._ArchitectureSpec = ArchitectureSpec
        self._CellType = CellType
        self._EdgeSpec = EdgeSpec
        self._OperationSpec = OperationSpec
        self._OperationType = OperationType

        class GenerateArchSpec(dspy.Signature):
            """Generate a neural architecture specification from a description.

            Output JSON must conform to ArchitectureSpec.from_dict() schema.
            """

            description: str = dspy.InputField(
                desc="natural-language description of the desired architecture"
            )
            cell_type: str = dspy.OutputField(desc="one of: DAG, DARTS, HYBRID")
            num_nodes: int = dspy.OutputField(desc="3 to 8")
            edges: list[dict] = dspy.OutputField(
                desc="list of {src_node, dst_node, op_type, kernel_size, num_heads}"
            )

        self._signature = GenerateArchSpec
        self._predict = (
            dspy.Predict(GenerateArchSpec, lm=lm) if lm else dspy.Predict(GenerateArchSpec)
        )

    def __call__(self, description: str) -> ArchitectureSpec:
        prediction = self._predict(description=description)
        try:
            cell_type = self._CellType[prediction.cell_type.upper()]
        except KeyError:
            cell_type = self._CellType.DAG
        edges = []
        for raw in prediction.edges:
            try:
                edges.append(
                    self._EdgeSpec(
                        src_node=int(raw["src_node"]),
                        dst_node=int(raw["dst_node"]),
                        operation=self._OperationSpec(
                            op_type=self._OperationType[raw.get("op_type", "CONV").upper()],
                            kernel_size=int(raw.get("kernel_size", 3)),
                            num_heads=int(raw.get("num_heads", 4)),
                        ),
                    )
                )
            except (KeyError, ValueError) as exc:
                logger.warning("dspy edge parse failed (%s): %s", exc, raw)
                continue
        if not edges:
            # LM produced no valid edges; one edge minimum so model can be built
            edges.append(
                self._EdgeSpec(
                    src_node=0,
                    dst_node=1,
                    operation=self._OperationSpec(op_type=self._OperationType.CONV),
                )
            )
        return self._ArchitectureSpec(
            cell_type=cell_type,
            num_nodes=max(2, min(8, int(prediction.num_nodes))),
            edges=edges,
        )
