# NAGME — Library Refactor Design

**Status:** design draft, 2026-04-19
**Goal:** Turn NAGME from a single-purpose CIFAR-10 NAS script into a reusable MAP-Elites quality-diversity engine with pluggable search spaces (legacy NAGME, OpenMythos, future). DSPy provides LM-driven mutation and literature-based archive seeding.

The design is **contract-first**: every module boundary has a typed schema, every cross-module call is covered by a smoke test (Pattern 1–6 from the integration-smoke-test skill).

---

## 1. Module Topology

```
┌──────────────────────────────────────────────────────────────────────┐
│                           nagme.core                                 │
│  Genome (Protocol) │ Mutator (Protocol) │ FitnessResult (Pydantic)  │
│  BehaviorFn (TypeAlias) │ FitnessFn (TypeAlias)                     │
└────────────────────────┬─────────────────────────────────────────────┘
                         │ implements
        ┌────────────────┼─────────────────────────────────┐
        │                │                                 │
┌───────▼─────────┐ ┌────▼───────────────┐ ┌───────────────▼────────┐
│ nagme.mapelites │ │ nagme.integrations │ │ nagme.integrations     │
│   .Grid         │ │   .nagme_native    │ │   .openmythos          │
│   .Searcher     │ │   (legacy wrapper) │ │   MythosGenome,        │
│                 │ │   ArchitectureSpec │ │   MythosMutator,       │
│                 │ │   as Genome        │ │   mythos_behavior_fn   │
└─────────────────┘ └─────────┬──────────┘ └────────────┬───────────┘
                              │                          │
                              ▼                          ▼
                  ┌─────────────────────┐     ┌──────────────────────┐
                  │ legacy nag_mapelites│     │ open_mythos          │
                  │ _qd*.py (untouched) │     │ (pinned-commit dep)  │
                  └─────────────────────┘     └──────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                  nagme.integrations.dspy_*                          │
│  dspy_mutator       — LM-guided ChainOfThought mutator (Goal 4b)    │
│  dspy_seeder        — RLM literature → genomes (Goal 4c-i)          │
│  dspy_behavior_disc — RLM behavior-dim discovery (Goal 4c-ii)       │
└─────────────────────────────────────────────────────────────────────┘
                              │ depends on
                              ▼
                       ┌──────────────┐
                       │   dspy>=2.5  │
                       └──────────────┘
```

Dependency direction is strict: **integrations depend on core; core depends on nothing in this repo.** Legacy `nag_mapelites_qd*.py` files are not modified — they continue to drive existing experiments. The `nagme_native` integration imports them and adapts their types to the core protocols.

---

## 2. Contract Boundaries

The integration-smoke-test skill calls these out as the highest-value test surface in any multi-module system. Each is a typed handshake; each is enforced by tests.

### Boundary B1 — Genome ↔ MAP-Elites engine

**Producer:** any integration module (`nagme_native`, `openmythos`, future).
**Consumer:** `nagme.mapelites.Grid` and `nagme.mapelites.Searcher`.

**Contract:**

```python
class Genome(Protocol):
    arch_id: str  # stable hash, used as grid dedup key

    def to_dict(self) -> dict[str, Any]: ...

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self: ...
```

**Invariants (smoke-test enforced):**
- `from_dict(g.to_dict())` produces an equal genome (Pattern 2: round-trip).
- `arch_id` is deterministic in `to_dict()` content (same dict → same id).
- `to_dict()` output is JSON-serializable (`json.dumps` does not raise).

**Failure modes to test (Pattern 4):**
- Empty collections in genome fields (`edges=[]` for ArchitectureSpec, `n_experts=0` for MythosGenome).
- Unicode in `arch_id`.
- Round-trip across pickle and JSON.

---

### Boundary B2 — Mutator contract

**Producer:** integration modules.
**Consumer:** `nagme.mapelites.Searcher`.

**Contract:**

```python
class Mutator(Protocol[G]):
    def mutate(self, genome: G) -> G: ...
```

**Invariants:**
- `mutate(g)` returns a Genome of the same concrete type.
- The returned genome is a **new** object (not the same reference). Tests assert `id(out) != id(g)`.
- `mutate(g).arch_id != g.arch_id` for at least 95% of calls (mutation produces meaningful change).

**Failure modes:**
- Mutator that occasionally returns the input unchanged (currently `SmartMutator` does this on exception — must change).
- Mutator that produces a genome failing its own `from_dict(to_dict(...))` round-trip.

---

### Boundary B3 — BehaviorFn contract

**Contract:**

```python
BehaviorFn: TypeAlias = Callable[[G], tuple[float, ...]]
```

**Invariants:**
- Returns a tuple of fixed length per integration (declared at construction).
- All elements are finite floats (no `nan`, no `inf` — searcher rejects).
- Deterministic for a given genome (call twice, get same descriptor).

**Smoke tests:**
- Build 100 random genomes, call behavior_fn on each, assert all-finite and consistent dimensionality.

---

### Boundary B4 — FitnessFn contract

**Contract:**

```python
class FitnessResult(BaseModel):
    score: float                          # the value MAP-Elites optimizes
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None              # populated if eval failed gracefully

FitnessFn: TypeAlias = Callable[[G], FitnessResult]
```

**Invariants:**
- Always returns `FitnessResult` (never raises). On failure, `error` is set and `score` is `-inf`.
- `score` is finite or `-inf`. No `nan` allowed (searcher invariant).
- `metadata` is JSON-serializable for grid persistence.

**Why Pydantic here, not Protocol:** the current legacy code returns dicts with arbitrary keys (`accuracy`, `composite`, `synflow`, `eval_method`, sometimes `error`). This contract forces a single typed shape across all fitness functions, which Pattern 1 (schema validation) catches automatically.

---

### Boundary B5 — Grid persistence contract

**Producer/Consumer:** `Grid.save_json()` / `Grid.load_json()`.

**Contract** (JSON schema):

```jsonc
{
  "version": "1",
  "behavior_dims": 5,
  "resolution": 10,
  "behavior_bounds": [[0.0, 1.0], ...],
  "elites": [
    {
      "cell_idx": [3, 1, 0, 4, 7],     // tuple as list
      "fitness": 0.612,
      "genome": { ... },                // genome.to_dict() output
      "behavior": [0.31, 0.12, ...],
      "metadata": { ... }
    }
  ],
  "stats": {
    "total_evaluations": 1234,
    "improvements": 42
  }
}
```

**Invariants:**
- `version` field present (current legacy code lacks this — easy to break compat).
- Round-trip: `load_json(save_json(grid)) == grid`.
- Tuple cell_idx round-trips correctly (legacy code's `tuple(map(int, k.strip('()').split(', ')))` parsing breaks on single-element tuples — fixed by encoding as list).

---

### Boundary B6 — MythosGenome ↔ MythosConfig

**Producer:** `nagme.integrations.openmythos.MythosGenome.to_config()`.
**Consumer:** `open_mythos.main.OpenMythos(cfg)`.

This is the most fragile boundary because OpenMythos is one day old and not pip-installable.

**Contract:**

```python
class MythosGenome(BaseModel):
    # mutable search-space dimensions
    prelude_layers: int = Field(ge=1, le=8)
    coda_layers: int = Field(ge=1, le=8)
    max_loop_iters: int = Field(ge=1, le=32)
    n_experts: int = Field(ge=4, le=128)
    n_experts_per_tok: int = Field(ge=1, le=8)
    expert_dim: int = Field(ge=128, le=4096)
    lora_rank: int = Field(ge=1, le=128)
    attn_type: Literal["mla", "gqa"]
    n_shared_experts: int = Field(ge=0, le=8)

    # locked fields (set at MythosGenome construction, not mutated)
    locked: LockedDims  # vocab_size, dim, n_heads, n_kv_heads, max_seq_len

    @model_validator(mode="after")
    def validate_invariants(self):
        assert self.n_experts_per_tok <= self.n_experts
        assert self.locked.dim % self.locked.n_heads == 0
        return self

    def to_config(self) -> "MythosConfig": ...
```

**Smoke tests (P3.2):**
- `from_config(genome.to_config()) == genome` (round-trip, Pattern 2).
- `OpenMythos(genome.to_config())` instantiates without raising (handshake, Pattern 3).
- All invariants enforced by validator (Pattern 4).

**Pinned dependency:** depend via `pip install git+https://github.com/kyegomez/OpenMythos.git@<sha>` with sha pinned in `pyproject.toml`. We do **not** submit upstream PRs — we vendor / pin instead. Smoke test skips with `pytest.importorskip("open_mythos")` when not installed.

---

### Boundary B7 — DSPy mutator handshake

**Producer:** `dspy.ChainOfThought(ProposeMutation)`.
**Consumer:** `DSPyMutator.mutate()`.

**Contract:**

```python
class MutationProposal(BaseModel):
    """Strictly-typed schema for what the LM is allowed to propose."""
    field_name: str                       # which genome field to mutate
    new_value: Any                        # new value (validated against genome schema)
    rationale: str                        # why this mutation was chosen

class ProposeMutation(dspy.Signature):
    """Propose a mutation that fills sparse archive regions or improves fitness."""
    parent_genome: dict = dspy.InputField(desc="genome.to_dict() output")
    archive_summary: str = dspy.InputField(desc="text summary of which behavior cells are empty")
    recent_history: list[dict] = dspy.InputField(desc="recent (mutation, parent_fit, child_fit) tuples")
    proposal: MutationProposal = dspy.OutputField()
```

**Invariants:**
- `proposal.field_name` must be in the parent genome's schema (validated post-hoc).
- `proposal.new_value` must satisfy the field's Pydantic constraints.
- On any validation failure, `DSPyMutator` falls back to the wrapped random mutator (no crash).

**Failure modes (Pattern 4):**
- LM returns malformed JSON.
- LM hallucinates field names not in genome.
- LM proposes value outside Field constraint range.
- LM returns empty proposal.

All four must be covered by smoke tests with mocked `dspy.LM` returning each malformed shape.

---

### Boundary B8 — RLM literature-seeding handshake

**Producer:** `dspy.RLM(ExtractGenomesFromPaper)`.
**Consumer:** `PaperSeeder.seed_archive()`.

**Contract:**

```python
class ExtractGenomesFromPaper(dspy.Signature):
    """Extract architecture genomes from a research paper that fit the target search space."""
    paper_text: str = dspy.InputField(desc="full paper PDF as text")
    search_space_schema: str = dspy.InputField(desc="JSON schema of target Genome class")
    genomes: list[dict] = dspy.OutputField(desc="list of genome.to_dict() outputs")
    citations: list[str] = dspy.OutputField(desc="page/section refs for each genome")
```

**Invariants:**
- Every dict in `genomes` round-trips through the target Genome's `from_dict` without raising.
- `len(genomes) == len(citations)` (1:1 mapping).
- Each genome's behavior descriptor is computable (no field that would crash `behavior_fn`).

**Why RLM not Predict here:** papers are 20+ pages, architecture tables are scattered across sections, ablation studies modify hyperparameters in deltas. RLM's Python sandbox lets the LM parse, validate, and iteratively refine across the whole document. Single `Predict` would either truncate or miss details.

---

## 3. Test Strategy by Pattern

| Pattern | Coverage | Files |
|---|---|---|
| **1. Schema validation** | Every Boundary above — Pydantic models reject malformed payloads in test mode. | All `test_*_boundary.py` |
| **2. Round-trip serialization** | B1, B5, B6, B7 (genomes, grid, configs, proposals). | `test_engine_boundaries.py`, `test_openmythos_boundary.py` |
| **3. Handshake per pair** | One test per edge in §1 module graph: `nagme_native → engine`, `openmythos → engine`, `dspy_mutator → engine`, `RLM → openmythos.MythosGenome`. | `test_engine_boundaries.py` |
| **4. Edge cases** | Empty genomes, max-size genomes, unicode, malformed LM output, missing OpenMythos install. | All test files, parametrized. |
| **5. Snapshot** | DSPy prompts (compiled MIPROv2 prompt JSON), Grid persistence format. | `test_dspy_integration.py` |
| **6. Golden path** | `examples/openmythos_search.py` runs end-to-end on CPU in <2 minutes; doubles as smoke. | `examples/`, also invoked from `tests/test_e2e.py` |
| **7. Auto-generated** | Generate one handshake test per `(integration, engine_method)` pair using `scripts/generate_smoke_tests.py`. | `tests/generated/` |

CI runs all of `tests/` after every change. Schema drift in any Pydantic model fails the build.

---

## 4. Implementation Phases (matches task list)

| Phase | Tasks | Output | Validates |
|---|---|---|---|
| **P1 — Stabilize** | P1.1–P1.4 | Existing results become defensible. Silent excepts gone, adapter bug fixed, DARTS deleted-or-fixed, README accurate. | Existing experiments still run; new tests catch the previously-silent bugs. |
| **P2 — Extract engine** | P2.1–P2.5 | `nagme.core` + `nagme.mapelites` + `nagme.integrations.nagme_native`. `TextToSpecEncoder` replaced by `dspy.Predict` (Goal 4a). | B1–B5 contracts enforced. Engine works on legacy arch space. |
| **P3 — OpenMythos** | P3.1–P3.4 | `nagme.integrations.openmythos` + runnable example + upstream PR. | B6 contract enforced. Engine works on a second, completely different search space. |
| **P4 — DSPy** | P4.1–P4.5 | LM-mutator (4b) + RLM literature seeder (4c-i) + RLM behavior-discovery (4c-ii). | B7, B8 contracts enforced. Mutation policy improves with experience; archive seeded from literature. |

Each phase ends with a green CI run including all prior phases' smoke tests. No phase ships if the previous phase's contracts can be broken without a test failure.

---

## 5. What This Design Refuses to Do

Calibration against your CLAUDE.md anti-slop rules:

- **No re-export shims.** `nagme.__init__` exports only what users need from one import: `MAPElites`, `Grid`, `FitnessResult`, the three protocols. Integrations are explicit imports (`from nagme.integrations.openmythos import MythosGenome`).
- **No abstract base classes.** Genome and Mutator are `Protocol`s — composition over inheritance.
- **No backwards-compatibility layer for the legacy code.** Legacy files stay untouched; the wrapper is the bridge. No `if legacy_arch_id_format:` branches anywhere.
- **No premature abstraction over genome types.** Two integrations (nagme_native, openmythos) is enough to validate the protocol — the third (and any future) just follow the same pattern. No metaclass, no registry, no factory.
- **No defensive validation between trusted internal modules.** Pydantic validates at the four external boundaries (B1, B4, B6, B7/B8) — the spots where AI-generated or LM-generated payloads enter trusted code. Internal `mapelites.Grid.add()` does not re-validate what it received from `Searcher`.

---

## 6. Open Questions

1. **Multi-objective MAP-Elites?** Current contract is scalar `score: float`. If we want Pareto-front MAP-Elites later (e.g., accuracy vs param-count vs latency), `FitnessResult.score` becomes `tuple[float, ...]`. Defer until needed.
2. **Async fitness eval?** Current contract is synchronous `Callable`. Real OpenMythos fitness involves model training — minutes per genome. Future v2: `AsyncFitnessFn` with a dispatcher so MAP-Elites can pipeline evaluations. Out of scope for v1.
3. **DSPy LM provider.** Defaults to whatever `dspy.settings.lm` is set to. Document that users must configure their own LM. Don't bundle credentials.
4. **Behavior dim discovery (4c-ii) output format.** Should RLM emit Python expressions that get `eval`'d (security risk) or pre-defined operators with parameters (safer, less expressive)? Tentative: pre-defined operators. Decide during P4.4 implementation.
