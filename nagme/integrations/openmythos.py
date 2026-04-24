"""OpenMythos search-space integration for NAGME MAP-Elites.

Treats `open_mythos.main.MythosConfig` as a 9-dimensional discrete search space.
Locked dims (vocab_size, dim, n_heads, n_kv_heads, max_seq_len) are set once at
genome construction; the mutator perturbs only the searchable subset.

Boundary B6 (DESIGN.md): MythosGenome ↔ MythosConfig round-trip is enforced by
Pydantic validators + smoke tests. open_mythos is imported lazily so this module
loads without it installed (skip tests with pytest.importorskip).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nagme.core import FitnessResult

if TYPE_CHECKING:  # avoid hard dep at import time
    from open_mythos.main import MythosConfig as _MythosConfig


# Search-space constants. Tuned to keep instantiation cheap on CPU.
PRELUDE_LAYERS_RANGE = (1, 8)
CODA_LAYERS_RANGE = (1, 8)
MAX_LOOP_ITERS_RANGE = (1, 32)
N_EXPERTS_RANGE = (4, 128)
N_EXPERTS_PER_TOK_RANGE = (1, 8)
EXPERT_DIM_RANGE = (128, 4096)
LORA_RANK_RANGE = (1, 128)
N_SHARED_EXPERTS_RANGE = (0, 8)
ATTN_TYPES = ("mla", "gqa")


class LockedDims(BaseModel):
    """Hardware-/dataset-determined dims that the mutator never touches."""

    model_config = ConfigDict(frozen=True)

    vocab_size: int = Field(default=32000, gt=0)
    dim: int = Field(default=128, gt=0)
    n_heads: int = Field(default=4, gt=0)
    n_kv_heads: int = Field(default=2, gt=0)
    max_seq_len: int = Field(default=512, gt=0)

    @model_validator(mode="after")
    def _heads_divide_dim(self) -> LockedDims:
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim {self.dim} must be divisible by n_heads {self.n_heads}")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads {self.n_heads} must be divisible by n_kv_heads {self.n_kv_heads}"
            )
        return self


class MythosGenome(BaseModel):
    """A point in OpenMythos config space. Implements nagme.core.Genome."""

    model_config = ConfigDict(frozen=True)

    prelude_layers: int = Field(ge=PRELUDE_LAYERS_RANGE[0], le=PRELUDE_LAYERS_RANGE[1])
    coda_layers: int = Field(ge=CODA_LAYERS_RANGE[0], le=CODA_LAYERS_RANGE[1])
    max_loop_iters: int = Field(ge=MAX_LOOP_ITERS_RANGE[0], le=MAX_LOOP_ITERS_RANGE[1])
    n_experts: int = Field(ge=N_EXPERTS_RANGE[0], le=N_EXPERTS_RANGE[1])
    n_experts_per_tok: int = Field(ge=N_EXPERTS_PER_TOK_RANGE[0], le=N_EXPERTS_PER_TOK_RANGE[1])
    expert_dim: int = Field(ge=EXPERT_DIM_RANGE[0], le=EXPERT_DIM_RANGE[1])
    lora_rank: int = Field(ge=LORA_RANK_RANGE[0], le=LORA_RANK_RANGE[1])
    n_shared_experts: int = Field(ge=N_SHARED_EXPERTS_RANGE[0], le=N_SHARED_EXPERTS_RANGE[1])
    attn_type: Literal["mla", "gqa"]

    locked: LockedDims = Field(default_factory=LockedDims)

    @model_validator(mode="after")
    def _experts_per_tok_le_total(self) -> MythosGenome:
        if self.n_experts_per_tok > self.n_experts:
            raise ValueError(
                f"n_experts_per_tok {self.n_experts_per_tok} > n_experts {self.n_experts}"
            )
        return self

    @classmethod
    def default(cls, locked: LockedDims | None = None) -> MythosGenome:
        """Small default for CPU-friendly demos."""
        return cls(
            prelude_layers=2,
            coda_layers=2,
            max_loop_iters=4,
            n_experts=8,
            n_experts_per_tok=2,
            expert_dim=256,
            lora_rank=8,
            n_shared_experts=1,
            attn_type="gqa",
            locked=locked or LockedDims(),
        )

    @property
    def arch_id(self) -> str:
        content = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha1(content.encode()).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MythosGenome:
        return cls.model_validate(d)

    def to_config(self) -> _MythosConfig:
        """B6: produce a MythosConfig OpenMythos can instantiate."""
        from open_mythos.main import MythosConfig

        return MythosConfig(
            vocab_size=self.locked.vocab_size,
            dim=self.locked.dim,
            n_heads=self.locked.n_heads,
            n_kv_heads=self.locked.n_kv_heads,
            max_seq_len=self.locked.max_seq_len,
            max_loop_iters=self.max_loop_iters,
            prelude_layers=self.prelude_layers,
            coda_layers=self.coda_layers,
            attn_type=self.attn_type,
            n_experts=self.n_experts,
            n_shared_experts=self.n_shared_experts,
            n_experts_per_tok=self.n_experts_per_tok,
            expert_dim=self.expert_dim,
            lora_rank=self.lora_rank,
        )

    @classmethod
    def from_config(cls, cfg: _MythosConfig) -> MythosGenome:
        return cls(
            prelude_layers=cfg.prelude_layers,
            coda_layers=cfg.coda_layers,
            max_loop_iters=cfg.max_loop_iters,
            n_experts=cfg.n_experts,
            n_experts_per_tok=cfg.n_experts_per_tok,
            expert_dim=cfg.expert_dim,
            lora_rank=cfg.lora_rank,
            n_shared_experts=cfg.n_shared_experts,
            attn_type=cfg.attn_type,
            locked=LockedDims(
                vocab_size=cfg.vocab_size,
                dim=cfg.dim,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                max_seq_len=cfg.max_seq_len,
            ),
        )


# ── Mutator ──────────────────────────────────────────────────────────────────

# field name -> (range tuple, step size for integer fields)
_INT_FIELDS: dict[str, tuple[tuple[int, int], int]] = {
    "prelude_layers": (PRELUDE_LAYERS_RANGE, 1),
    "coda_layers": (CODA_LAYERS_RANGE, 1),
    "max_loop_iters": (MAX_LOOP_ITERS_RANGE, 2),
    "n_experts": (N_EXPERTS_RANGE, 4),
    "n_experts_per_tok": (N_EXPERTS_PER_TOK_RANGE, 1),
    "expert_dim": (EXPERT_DIM_RANGE, 64),
    "lora_rank": (LORA_RANK_RANGE, 4),
    "n_shared_experts": (N_SHARED_EXPERTS_RANGE, 1),
}


class MythosMutator:
    """Pick one field uniformly, perturb with ±step or swap categorical."""

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()
        self.field_names = list(_INT_FIELDS.keys()) + ["attn_type"]

    def mutate(self, genome: MythosGenome) -> MythosGenome:
        """Try up to 5 mutations until one validates (handles invariants)."""
        for _ in range(5):
            field_name = self.rng.choice(self.field_names)
            new_value = self._propose(genome, field_name)
            updates = {field_name: new_value}
            if field_name == "n_experts" and new_value < genome.n_experts_per_tok:
                updates["n_experts_per_tok"] = new_value
            try:
                return genome.model_copy(update=updates)
            except Exception:  # Pydantic validation failed; try another field
                continue
        return genome.model_copy(update={})  # fallback: no-op (caller may detect)

    def _propose(self, genome: MythosGenome, field_name: str) -> Any:
        if field_name == "attn_type":
            other = [t for t in ATTN_TYPES if t != genome.attn_type]
            return self.rng.choice(other)
        (lo, hi), step = _INT_FIELDS[field_name]
        current = getattr(genome, field_name)
        delta = self.rng.choice([-step, step, -step * 2, step * 2])
        return max(lo, min(hi, current + delta))


# ── Behavior functions ───────────────────────────────────────────────────────


def mythos_behavior_fast(genome: MythosGenome) -> tuple[float, float, float, float]:
    """4-D config-only descriptor. No model instantiation. Fast."""
    cfg = genome
    total_depth = cfg.prelude_layers + cfg.coda_layers + cfg.max_loop_iters
    max_depth = PRELUDE_LAYERS_RANGE[1] + CODA_LAYERS_RANGE[1] + MAX_LOOP_ITERS_RANGE[1]
    depth_ratio = total_depth / max_depth
    expert_sparsity = cfg.n_experts_per_tok / cfg.n_experts
    expert_size_ratio = cfg.expert_dim / EXPERT_DIM_RANGE[1]
    attn_binary = 1.0 if cfg.attn_type == "mla" else 0.0
    return (depth_ratio, expert_sparsity, expert_size_ratio, attn_binary)


def mythos_behavior_full(genome: MythosGenome) -> tuple[float, float, float, float, float]:
    """5-D descriptor. Adds spectral radius ρ(A) — requires model instantiation."""
    fast = mythos_behavior_fast(genome)
    rho = _spectral_radius(genome)
    return (*fast, rho)


def _spectral_radius(genome: MythosGenome) -> float:
    """Read ρ(A) from LTIInjection.get_A(). Diagonal A → ρ = max|diag|."""
    import torch
    from open_mythos.main import OpenMythos

    cfg = genome.to_config()
    with torch.no_grad():
        model = OpenMythos(cfg)
        a_diag = model.recurrent.injection.get_A()
        rho = float(a_diag.abs().max().item())
        del model
    return rho


# ── Zero-shot fitness (placeholder for real training-based fitness) ──────────


def zero_shot_mythos_fitness(
    genome: MythosGenome, num_probes: int = 4, seq_len: int = 64
) -> FitnessResult:
    """Zen-Score-style proxy: log-variance of model output on random tokens.

    This is a placeholder so the demo runs without training. For real research,
    replace with validation-loss-based fitness on your task.
    """
    try:
        import torch
        from open_mythos.main import OpenMythos
    except ImportError as exc:
        return FitnessResult(score=float("-inf"), error=f"open_mythos not installed: {exc}")

    try:
        cfg = genome.to_config()
        model = OpenMythos(cfg).eval()
        param_count = sum(p.numel() for p in model.parameters())
        log_vars = []
        with torch.no_grad():
            for _ in range(num_probes):
                tokens = torch.randint(0, cfg.vocab_size, (1, seq_len))
                out = model(tokens, n_loops=2)
                log_vars.append(math.log(float(out.var().item()) + 1e-10))
        del model
        mean_log_var = sum(log_vars) / len(log_vars)
        # Reward expressivity, penalize size: score = log_var - α * log(params)
        score = mean_log_var - 0.1 * math.log(param_count + 1)
        return FitnessResult(
            score=score,
            metadata={
                "log_var": mean_log_var,
                "param_count": param_count,
                "arch_id": genome.arch_id,
            },
        )
    except Exception as exc:
        return FitnessResult(score=float("-inf"), error=f"fitness eval crashed: {exc!r}")


def random_mythos_genome(
    rng: random.Random | None = None, locked: LockedDims | None = None
) -> MythosGenome:
    """Sample a random valid genome (used by Searcher when grid is empty)."""
    rng = rng or random.Random()
    n_experts = rng.choice([4, 8, 16, 32, 64])
    return MythosGenome(
        prelude_layers=rng.randint(*PRELUDE_LAYERS_RANGE),
        coda_layers=rng.randint(*CODA_LAYERS_RANGE),
        max_loop_iters=rng.randint(*MAX_LOOP_ITERS_RANGE),
        n_experts=n_experts,
        n_experts_per_tok=rng.randint(1, min(n_experts, 4)),
        expert_dim=rng.choice([128, 256, 512, 1024]),
        lora_rank=rng.choice([4, 8, 16, 32]),
        n_shared_experts=rng.randint(*N_SHARED_EXPERTS_RANGE),
        attn_type=rng.choice(ATTN_TYPES),
        locked=locked or LockedDims(),
    )


def openmythos_spectral_evaluator(
    model_factory,
    dataset_factory,
    num_steps: int = 500,
    abort_threshold: float = 50.0,
    device: str = "cuda",
    learning_rate: float = 1e-3,
):
    """Return a SpectralProxyFitness evaluator configured for OpenMythos.

    model_factory: Callable[MythosGenome, torch.nn.Module] — builds the model.
    dataset_factory: Callable[[], DataLoader] — supplies pretraining data.

    Defaults match IMPLEMENTATION_PLAN.md §A4 (500 steps, threshold 50.0).
    """
    from nagme.evaluators import SpectralProxyFitness

    if SpectralProxyFitness is None:  # torch missing
        raise ImportError(
            "openmythos_spectral_evaluator requires torch. "
            "pip install 'nagme[vision]' or `pip install torch`."
        )
    return SpectralProxyFitness(
        model_factory=model_factory,
        dataset_factory=dataset_factory,
        num_steps=num_steps,
        abort_threshold=abort_threshold,
        device=device,
        learning_rate=learning_rate,
    )
