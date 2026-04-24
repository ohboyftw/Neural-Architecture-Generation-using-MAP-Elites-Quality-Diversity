# Research: `nagme.skills.search_space_from_config`

**Status:** scoping — design + prior-art landscape only, no implementation.
**Date:** 2026-04-20.
**Goal:** scope a Claude Code skill that takes a Pydantic `BaseModel` config (e.g. `MythosConfig`) and auto-emits a NAGME `Genome` + `Mutator` + bounds, so a user only writes a fitness function for any new search space.

---

## 1. Executive summary

The three existing NAGME integrations (`openmythos.py`, `nasbench201.py`,
`scaffold_search.py`) each hand-write ~70–120 lines of mostly-mechanical
Pydantic model + `Mutator` class around a small kernel of domain-specific
choices: which fields are searchable, what the bounds are, and which
invariants must hold. Pydantic v2's `model_fields` API exposes everything
needed — bounds (`annotated_types.Gt/Le/...`), `Literal` choices,
nested `BaseModel`s, frozen state, and registered model validators —
so the mechanical parts are recoverable from the config schema alone.

**Recommended design:** a Claude Code skill at
`.claude/skills/search-space-from-config/SKILL.md` that **emits a Python
file**, not a runtime object. The skill takes (a) an import path to the
config `BaseModel`, (b) a list of field names to mark *searchable* (others
become a frozen "locked" sub-model), (c) optional per-field overrides
(step size, choice subsets), and writes
`nagme/integrations/<name>.py` containing `<Name>Genome`, `<Name>Mutator`,
`random_<name>_genome`, plus a stub `<name>_behavior_simple` and a
TODO-marked fitness function. File-emission matches Anthropic's
`claude-api` skill pattern (generated files over dynamic objects;
[skills docs](https://code.claude.com/docs/en/skills), accessed
2026-04-20). The user adds the fitness function and a real behavior
descriptor; everything else round-trips from the schema.

**What this is *not*:** a hyperparameter optimizer like Optuna, Ax, NNI,
or SMAC3. Those frameworks each define their own *search-space DSL*
(`trial.suggest_int`, `RangeParameter`, JSON spec, `ConfigSpace`) and
require a manual translation from the user's typed config. NAGME's
contract (`Genome` + `Mutator` protocols in `core.py`) is already
Pydantic-native. The right move is a one-time codegen that produces the
exact file a human would write, not yet another runtime DSL.

**Effort estimate:** ~6 hours total to round-trip the three existing
genomes (Phase A: 3h walker + tests, Phase B: 2h Mutator codegen, Phase C:
1h skill packaging). See §7.

---

## 2. Prior art landscape

For each library, I checked: how the search space is *expressed*, what
*type-driven introspection* it does, and where it *breaks down* relative
to NAGME's needs (frozen sub-configs, `model_validator` invariants,
fixed-length `tuple[Literal, ...]` like NB201 edges).

| Library | Space expression | Type-hint inference? | Bounds / choices / nested | Conditional / invariant support | Gap vs NAGME |
|---|---|---|---|---|---|
| **Optuna** ≥4.8 | Imperative `trial.suggest_int/_float/_categorical` inside the objective ([docs](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/002_configurations.html), accessed 2026-04-20) | No — runtime define-by-run, no schema walk | Yes / yes / via Python control flow | Conditionals via `if` in objective; **no invariant validators** | User still hand-writes the suggest calls; no Pydantic bridge |
| **Ax / BoTorch** | Declarative `SearchSpace([RangeParameter, ChoiceParameter, FixedParameter], parameter_constraints=[...])` ([docs](https://ax.dev/), accessed 2026-04-20) | No | Yes / yes / no nested models | Linear `ParameterConstraint` only — `SearchSpace` accepts only Range/Choice ([Ax issue #621](https://github.com/facebook/Ax/issues/621), accessed 2026-04-20) | Can't express `n_heads % n_kv_heads == 0`; no `tuple[Literal, ...]` |
| **Ray Tune** | `tune.choice / tune.uniform / tune.sample_from` in a dict ([docs](https://docs.ray.io/en/latest/tune/api/search_space.html), accessed 2026-04-20) | No — just `param_space=dict(...)` | Yes / yes / nested dicts only | `tune.sample_from(lambda spec: ...)` for conditional sampling | Conditional sampling uses a closure; no schema-introspection path |
| **Hyperopt** | `hp.choice / hp.uniform / hp.quniform` in a stochastic expression graph ([docs](http://hyperopt.github.io/hyperopt/getting-started/search_spaces/), accessed 2026-04-20) | No | Yes / yes / via nested dicts (`hp.choice` of dicts = conditional sub-space) | Conditional via nested `hp.choice`; no invariant enforcement | Same shape as Optuna; no schema bridge |
| **SMAC3 / ConfigSpace** | `ConfigurationSpace({"a": (0.1, 1.5), "b": (2, 10), "c": ["mouse", "cat", "dog"]})` ([repo](https://github.com/automl/ConfigSpace), accessed 2026-04-20) | No | Yes / yes / no | Native conditional + forbidden clauses (closest to invariants) | DSL is a separate config-space object; no Pydantic bridge |
| **NNI** | JSON file with `_type` + `_value` per variable; nested sub-spaces with `_name` discriminator ([docs](https://nni.readthedocs.io/en/v2.2/Tutorial/SearchSpaceSpec.html), accessed 2026-04-20) | No | Yes / yes / nested via discriminated dicts | Conditional via nested choice; no model-level invariants | Authoring in JSON, not Python; loses static types |
| **AutoGluon** | `ag.space.Real / Int / Categorical / Bool / Dict` ([docs](https://auto.gluon.ai/), accessed 2026-04-20) | No | Yes / yes / nested via `Dict` | First-value-as-default; no invariants | Same imperative shape; no schema bridge |
| **Pydantic AI** | `StructuredDict()` / `BaseModel` for **LLM output schemas**, not search ([docs](https://ai.pydantic.dev/output/), accessed 2026-04-20) | Yes — generates JSON schema for LLM | Yes / yes / yes (full Pydantic) | Validators run, but no search-space semantics | Different problem (LLM I/O, not optimization) |
| **VisionForge** (small, 2025) | "Modular PyTorch framework: Pydantic schemas + Optuna" ([repo](https://github.com/tomrussobuilds/visionforge), accessed 2026-04-20) | Partial — Pydantic for *config validation*, manual Optuna `suggest_*` for search | Yes / yes / nested models | No | Closest to our idea but *still hand-writes the Optuna trial code* — does not auto-derive from the Pydantic schema |

**The headline gap:** every framework expects you to hand-translate the
typed config into its own DSL. None walks `model_fields` and
`FieldInfo.metadata` to derive the search space, and none preserves
`model_validator` invariants for free during mutation. NAGME's
`MythosMutator._propose` already shows the pattern (try a mutation,
let Pydantic re-validate, retry on `ValidationError`) — codegen can
mass-produce it.

**Recent NAS / AutoML papers (2024–2025) on automated search-space construction:**

- **VQ-Elites** (arXiv:2504.08057) — autonomous behavior-space construction for QD via vector-quantized VAEs ([abs](https://arxiv.org/abs/2504.08057), accessed 2026-04-20). Different axis: discovers *behaviors* unsupervised, not *parameter spaces from typed configs*. Adjacent, not overlapping.
- **PhaseNAS** (arXiv:2507.20592) — LLM exploration phase generates architectural variants from natural-language constraints. No typed-config bridge.
- **LLM-NAS** (arXiv:2510.01472) — LLM proposals constrained by hardware-awareness. Same shape.
- **Enhancing LLM-Based NN Generation** (arXiv:2512.24120) — Few-Shot Architecture Prompting; LLM emits architectures from examples, not from a typed schema.
- **RevoNAD** (arXiv:2512.05403) — adaptively-shaped design space of architectural schemata; closer to our spirit but still operates on its own internal schema language, not Pydantic.

**Conclusion:** no library auto-generates a search space from a typed
Pydantic config and no NAS paper does the same with the
`model_fields → mutator` shape. The skill is a small, defensible
contribution that slots cleanly under NAGME's existing protocols.

---

## 3. Pydantic introspection cookbook

Concrete snippets for every case the three existing genomes hit. Source
for the API surface: [Pydantic Fields docs](https://pydantic.dev/docs/validation/latest/concepts/fields/) (accessed 2026-04-20).

### 3.1 Numeric bounds via `Field(ge=, le=, gt=, lt=)` or `Annotated[T, Gt(...)]`

Pydantic v2 stores constraints as `annotated_types.Gt / Ge / Lt / Le`
objects in `FieldInfo.metadata`. Both spellings collapse to the same
metadata:

```python
from typing import Annotated, get_args, get_origin
from annotated_types import Ge, Le, Gt, Lt
from pydantic import BaseModel, Field

class M(BaseModel):
    x: int = Field(ge=1, le=8)
    y: Annotated[int, Ge(0), Le(128)]

def numeric_bounds(model: type[BaseModel], name: str) -> tuple[int | float | None, int | float | None]:
    fi = model.model_fields[name]
    lo = hi = None
    for c in fi.metadata:
        if isinstance(c, (Ge, Gt)):
            lo = c.ge if isinstance(c, Ge) else c.gt + 1   # int-only nudge; floats handled separately
        if isinstance(c, (Le, Lt)):
            hi = c.le if isinstance(c, Le) else c.lt - 1
    return lo, hi

assert numeric_bounds(M, "x") == (1, 8)
assert numeric_bounds(M, "y") == (0, 128)
```

**Edge case in MythosGenome:** every searchable field uses
`Field(ge=PRELUDE_LAYERS_RANGE[0], le=PRELUDE_LAYERS_RANGE[1])` — the
range constants are module-level tuples. The walker recovers
`(lo, hi)` directly from `metadata`, then the codegen *re-emits* them
as named module-level constants (`PRELUDE_LAYERS_RANGE = (1, 8)`) for
readability. No need to re-import the constants — the values are
materialized in metadata.

### 3.2 Categorical choices via `Literal[...]`

```python
from typing import Literal, get_args, get_origin

class M(BaseModel):
    attn_type: Literal["mla", "gqa"]

def literal_choices(model: type[BaseModel], name: str) -> tuple | None:
    ann = model.model_fields[name].annotation
    if get_origin(ann) is Literal:
        return get_args(ann)
    return None

assert literal_choices(M, "attn_type") == ("mla", "gqa")
```

**Used by:** `MythosGenome.attn_type`, `ScaffoldGenome.scaffold_type`
and `sub_lm`, every entry in `NB201Genome.edges` (see §3.5 for the tuple
case).

### 3.3 Frozen state and `model_config`

Two flavors: **field-level** (`Field(frozen=True)`) and **model-level**
(`model_config = ConfigDict(frozen=True)`). NAGME uses the model-level
form on every Genome and on `LockedDims`.

```python
def is_frozen_field(model: type[BaseModel], name: str) -> bool:
    return bool(model.model_fields[name].frozen)

def is_frozen_model(model: type[BaseModel]) -> bool:
    return bool(model.model_config.get("frozen", False))
```

### 3.4 Nested `BaseModel` (the LockedDims case)

```python
def is_nested_model(model: type[BaseModel], name: str) -> bool:
    ann = model.model_fields[name].annotation
    try:
        return isinstance(ann, type) and issubclass(ann, BaseModel)
    except TypeError:
        return False
```

**The locked-vs-mutable split.** `MythosGenome` separates *hardware-dimensions*
(`LockedDims`) from searchable hyperparameters. A naive walker would
either (a) mutate everything (breaking `n_heads % n_kv_heads == 0`) or
(b) mutate nothing nested. The skill's design choice: **the user passes
`searchable_fields` explicitly**; everything not on that list goes into a
frozen `<Name>Locked` sub-model. The skill detects existing nested
`BaseModel` fields and treats *them* as already-locked (don't recurse,
don't mutate).

### 3.5 Fixed-length `tuple[Literal, Literal, ...]` (the NB201 case)

`NB201Genome.edges: tuple[NB201Op, NB201Op, NB201Op, NB201Op, NB201Op, NB201Op]`
where `NB201Op = Literal["none", "skip_connect", "nor_conv_1x1", "nor_conv_3x3", "avg_pool_3x3"]`.

```python
def is_fixed_tuple_of_literals(annotation) -> tuple[int, tuple] | None:
    """Returns (length, choices) if annotation is tuple[Literal, ...] of fixed length, else None."""
    if get_origin(annotation) is not tuple:
        return None
    args = get_args(annotation)
    if not args or args[-1] is Ellipsis:
        return None  # variable-length tuple — out of scope for v1
    # All elements must be the same Literal
    if not all(get_origin(a) is Literal for a in args):
        return None
    choice_sets = [get_args(a) for a in args]
    if len(set(choice_sets)) != 1:
        return None  # heterogeneous tuple — out of scope
    return (len(args), choice_sets[0])
```

For NB201 this returns `(6, ("none", "skip_connect", ...))`. The
generated Mutator does single-edge op-flip exactly like
`NB201Mutator.mutate`.

### 3.6 Detecting `model_validator` (the invariant case)

The two invariants in NAGME genomes:
- `LockedDims._heads_divide_dim`: `dim % n_heads == 0 and n_heads % n_kv_heads == 0`
- `MythosGenome._experts_per_tok_le_total`: `n_experts_per_tok <= n_experts`

The walker doesn't need to *understand* these — it needs to (a) detect
they exist so it can warn the user, and (b) make sure the generated
mutator's retry-on-validation-error loop is preserved.

```python
def has_model_validators(model: type[BaseModel]) -> bool:
    decs = getattr(model, "__pydantic_decorators__", None)
    return bool(decs and decs.model_validators)

def list_model_validators(model: type[BaseModel]) -> list[str]:
    decs = getattr(model, "__pydantic_decorators__", None)
    if not decs:
        return []
    return list(decs.model_validators.keys())
```

**Critical design rule:** the generated `Mutator.mutate` always wraps
`genome.model_copy(update=...)` in `try/except` and retries up to
N times. This is exactly what `MythosMutator.mutate` does today; we just
emit the same shape unconditionally so unknown invariants are handled.
For *known* invariants between two fields (e.g.
`n_experts_per_tok ≤ n_experts`), the user can pass a dict of
`coupled_fields={"n_experts": ["n_experts_per_tok"]}` to make the
mutator co-clamp — same trick `MythosMutator` does inline.

### 3.7 Discriminated unions (out of scope for v1, noted for v2)

Pydantic discriminated unions ([docs](https://docs.pydantic.dev/latest/concepts/unions/), accessed 2026-04-20) let one
field be `Union[Cat, Dog, Lizard]` keyed by a `pet_type: Literal[...]`
discriminator. None of NAGME's three genomes uses this. Recommendation:
detect and *refuse* with a clear error; revisit if a future search space
needs sub-architecture types (e.g. "attention block: MLA-config |
GQA-config | MQA-config" with different sub-fields per choice).

### 3.8 Not handled (and why that's fine for round-tripping)

| Pydantic feature | Skill v1 behavior | Why fine |
|---|---|---|
| `Optional[T]` / `T | None` | Refuse — ambiguous mutation semantics | None of NAGME's genomes use it |
| Variable-length `tuple[T, ...]` / `list[T]` | Refuse | NB201 is fixed-length; new variable-length cases need a custom mutator |
| Recursive models | Refuse | Not present |
| `field_validator` (per-field) | Detect + warn, retry-loop catches it | Same as model_validator handling |
| Custom types (`SecretStr`, `EmailStr`, ...) | Refuse | Not relevant to NAS configs |

---

## 4. The proposed skill design

### 4.1 Layout

Following Anthropic's [Claude Code skill conventions](https://code.claude.com/docs/en/skills) (accessed
2026-04-20) and the Pydantic-codegen-as-files philosophy from the
`claude-api` skill (generated files over runtime objects):

```
.claude/skills/search-space-from-config/
├── SKILL.md                          # main playbook (≤300 lines)
├── reference.md                      # full FieldInfo cookbook (long-tail)
├── examples/
│   ├── round_trip_mythos.md          # input config → expected output
│   ├── round_trip_nb201.md
│   └── round_trip_scaffold.md
└── scripts/
    └── walk_schema.py                # pure-Python introspection helper
                                      # (returns a JSON IR; codegen done
                                      # by Claude in the calling session)
```

The script is *introspection only* (deterministic, testable). The
*codegen* is Claude rendering Jinja-style snippets in the conversation —
matching the "Claude orchestrates, scripts do heavy lifting" pattern in
the codebase-visualizer example from the skills docs.

### 4.2 Invocation

```
/search-space-from-config <module.path:ConfigClass> <name> [searchable=field1,field2,...] [locked=field3,...]
```

Example for round-tripping Mythos:

```
/search-space-from-config open_mythos.main:MythosConfig mythos \
  searchable=prelude_layers,coda_layers,max_loop_iters,n_experts,n_experts_per_tok,expert_dim,lora_rank,n_shared_experts,attn_type \
  locked=vocab_size,dim,n_heads,n_kv_heads,max_seq_len \
  coupled='{"n_experts": ["n_experts_per_tok"]}'
```

### 4.3 Behavior — what it does, in order

1. **Import the config class** at the given path. Fail loudly if absent.
2. **Walk `model_fields`** with the helpers in §3. Build an intermediate
   representation (IR):
   ```python
   {
     "name": "Mythos",
     "searchable": [
       {"name": "prelude_layers", "kind": "int_range", "lo": 1, "hi": 8, "step": 1},
       {"name": "attn_type", "kind": "literal_choice", "choices": ["mla", "gqa"]},
       ...
     ],
     "locked": [
       {"name": "vocab_size", "kind": "int_range", "lo": 1, "hi": None, "default": 32000},
       ...
     ],
     "coupled": {"n_experts": ["n_experts_per_tok"]},
     "validators_detected": ["_heads_divide_dim", "_experts_per_tok_le_total"],
   }
   ```
3. **Print the IR** as a JSON block in the conversation so the user can
   sanity-check (NAGME's `LockedDims` invariant should appear in
   `validators_detected`).
4. **Render the file** at `nagme/integrations/<name>.py` containing:
   - `<Name>Locked` (frozen sub-model with the locked fields, default
     values from the source) — *only emitted if there's at least one
     locked field*.
   - `<Name>Genome` (frozen) with the searchable fields, including
     module-level `_RANGE` constants for ints/floats and `_CHOICES`
     tuples for literals.
   - `<Name>Mutator` with the standard "pick field → propose → retry up
     to 5" pattern from `MythosMutator.mutate` / `NB201Mutator.mutate`.
   - `random_<name>_genome` with a Pydantic-validating sampler.
   - Stub `<name>_behavior_simple` returning a normalized tuple of all
     searchable scalars (placeholder; user replaces with real
     descriptors).
   - Stub `<name>_fitness` raising `NotImplementedError("user must
     implement")` — clearly TODO-marked.
5. **Emit a test** at `tests/test_<name>_integration.py` that asserts:
   - `<Name>Genome.from_dict(g.to_dict()) == g` round-trips
   - `<Name>Mutator().mutate(g)` returns a different `arch_id`
   - `<name>_behavior_simple(g)` returns a finite tuple of the expected
     length
   - the new module satisfies the protocols from `nagme.core` (Genome,
     Mutator, BehaviorFn return-type)

### 4.4 What the skill does *not* do

- **Doesn't implement fitness.** Stub raises `NotImplementedError` with
  a comment pointing at the user's task.
- **Doesn't propose a behavior space.** Falls back to "normalize each
  searchable scalar by its range, concatenate." That's what
  `mythos_behavior_fast` and `nb201_behavior_default` start as before
  the RLM-discovery pass refines them. The discovered-behavior pipeline
  (E1/E8b in HANDOFF.md) takes over from there.
- **Doesn't handle every Pydantic feature** — see §3.8.
- **Doesn't auto-derive `coupled_fields`.** The user passes them
  explicitly. (Auto-deriving would require parsing the AST of every
  `model_validator` — a v2 stretch goal.)

---

## 5. Validated test cases (the round-trip set)

The skill is *correct* iff it can regenerate the three existing
integration files from their (config-class, args) pairs and the
generated tests pass.

### 5.1 Fixture A — OpenMythos

**Input:** `open_mythos.main.MythosConfig` (the existing config NAGME
imports) + the args in §4.2.

**Expected output deltas vs `nagme/integrations/openmythos.py`:**
- `LockedDims` → identical (frozen sub-model, default values, validator).
  The validator (`_heads_divide_dim`) does not need to be regenerated;
  it lives on `MythosConfig` already and the round-trip via
  `to_config()` will preserve it. *Open question: does the skill emit
  a `LockedDims` shadow class or reuse the source config's locked
  fields directly?* Recommendation: emit a thin shadow with the locked
  fields only — the source config may include unrelated fields the
  Genome doesn't need.
- `MythosGenome` → identical fields, identical `arch_id`/`to_dict`/
  `from_dict`. The `_experts_per_tok_le_total` validator must be
  preserved — the codegen sees `coupled_fields={"n_experts": ["n_experts_per_tok"]}`
  and emits both the validator *and* the inline co-clamp logic in the
  mutator.
- `MythosMutator` → identical structure, possibly different
  step values if the user doesn't pass them. **This is the gap:** the
  current file has hand-tuned per-field steps (`max_loop_iters` step=2,
  `n_experts` step=4, `expert_dim` step=64). The skill defaults to step=1
  for ints; the user must pass `steps={...}` to match. Acceptable —
  step tuning is genuinely domain-specific.
- `to_config()` / `from_config()` boundary methods → **emitted only if
  the user supplies a flag `--with-config-roundtrip`**. This is the
  B6 boundary in DESIGN.md and shouldn't be emitted by default for
  configs that are themselves the runtime object.

### 5.2 Fixture B — NAS-Bench-201

**Input:** a synthetic `NB201Config` (the skill needs *some* Pydantic
class to introspect — NB201 doesn't have one yet, so the test fixture
provides):

```python
class NB201Config(BaseModel):
    edges: tuple[NB201Op, NB201Op, NB201Op, NB201Op, NB201Op, NB201Op]
```

**Expected output:** `NB201Genome` identical to current; `NB201Mutator`
identical (single-edge op-flip + arch_id-distinctness retry). The
fixed-tuple-of-literals detector (§3.5) is the load-bearing piece.

**This fixture validates the most novel part of the walker.** If it
fails, the skill is not viable for cell-search spaces.

### 5.3 Fixture C — Scaffold

**Input:** the existing `ScaffoldGenome` is itself usable as the input
config (it's a frozen Pydantic with `Literal` and bounded `Field` —
ironically the most directly self-describing of the three).

**Expected output:** identical genome; mutator identical to
`ScaffoldMutator` (one-field mutation with `Literal` swap and
bounded float perturbation). The float-bounds case is exercised here
(`temperature: float = Field(ge=0.0, le=1.5)`).

### 5.4 Test-fixture file layout

```
tests/skills/search_space_from_config/
├── conftest.py                       # fixtures = the three input configs
├── test_round_trip_mythos.py
├── test_round_trip_nb201.py
└── test_round_trip_scaffold.py
```

Each test asserts: (a) generated module imports cleanly, (b) generated
`<Name>Genome` round-trips a known instance via
`from_dict(to_dict())`, (c) generated `<Name>Mutator.mutate` produces
a distinct `arch_id`, (d) the generated module satisfies
`isinstance(g, Genome)` and `isinstance(m, Mutator)` against
`nagme.core` protocols.

The pass criterion is **behavioral equivalence**, not byte-identical
output. Hand-curated step values, comment formatting, and field
ordering are allowed to drift.

---

## 6. Open questions / known limits

1. **Per-field step sizes.** The mutator's step (e.g. `expert_dim`
   step=64) is the genuinely-tuned bit and can't come from the schema.
   v1 default = 1 for ints, 0.1 for floats; user override required for
   correctness on Mythos. **Not a bug, a documented limitation.**
2. **Validator AST parsing.** Auto-deriving `coupled_fields` from
   `model_validator` bodies would let the skill catch
   `n_experts_per_tok ≤ n_experts` automatically. Out of scope for v1.
   v2 candidate using `ast.parse(inspect.getsource(validator))`.
3. **Behavior descriptor.** The skill emits a stub. The whole NAGME
   research arc (E1/E8b) is about discovering this *with an RLM*. The
   skill's stub feeds into the existing `dspy_behavior_discovery` pipeline
   as the input — which is the correct factoring.
4. **Fitness.** Always user-supplied. The skill emits a `raise
   NotImplementedError` stub, not a placeholder that returns garbage —
   garbage placeholders have bitten too many codegen tools.
5. **Non-Pydantic configs.** Out of scope. NAGME's three integrations
   are all Pydantic. `dataclasses` would need a parallel walker.
6. **Discriminated unions / `Optional` / variable-length collections.**
   §3.7 + §3.8 — explicit refusal with clear error message.
7. **Coupling with the LM-driven mutator** (`dspy_mutator.py`). The
   generated `<Name>Mutator` is the *baseline* random mutator. The
   LM-driven path is orthogonal and shouldn't be touched.
8. **`to_config()` round-trip boundary.** Optional flag (§5.1). Default
   off because most search spaces don't have a separate runtime config
   class — `ScaffoldGenome` and `NB201Genome` use the genome directly.

---

## 7. Implementation effort estimate

Total: **~6 hours** for the round-trip set. Breakdown:

| Phase | Work | Hours | Deliverable |
|---|---|---|---|
| **A** | `walk_schema.py` — pure introspection: numeric bounds (§3.1), Literal choices (§3.2), frozen state (§3.3), nested BaseModel (§3.4), fixed-tuple-of-Literals (§3.5), validator detection (§3.6). Returns IR dict. Plus unit tests on synthetic Pydantic classes. | 3 | `scripts/walk_schema.py` + `tests/skills/test_walk_schema.py` |
| **B** | Codegen templates (Genome / Mutator / random sampler / behavior stub / fitness stub / boundary tests). Hand-written Python f-string templates rendered by Claude in-session — no Jinja dep. Round-trip tests for the three fixtures (§5). | 2 | Three `nagme/integrations/<name>_generated.py` files passing the tests |
| **C** | Skill packaging: `SKILL.md` (≤300 lines), `reference.md` (the long §3 cookbook), `examples/` with the three round-trip transcripts. | 1 | `.claude/skills/search-space-from-config/` |

**De-risking:** Phase A is the only novel work (the walker). Phases B
and C are mechanical once A is correct. If Phase A's `walk_schema.py`
passes the three fixture-introspection tests, the rest is bounded.

**What ships next, if the skill works on the three round-trips:** the
"new search space" workflow becomes:

```
1. user writes a Pydantic config class for the architecture family
2. /search-space-from-config <path> <name> searchable=... locked=...
3. user implements <name>_fitness
4. /run-experiment with the discovered-behavior pipeline (E8b shape)
```

That's the autonomy claim NAGME's preprint hints at in §4.3 (the
"engine generalizes across families" plot) made operational.

---

## Sources

- [Optuna 4.8 — Pythonic Search Space](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/002_configurations.html) (accessed 2026-04-20)
- [Ax / BoTorch — Adaptive Experimentation Platform](https://ax.dev/) (accessed 2026-04-20)
- [Ax issue #621 — ParameterConstraint limitations](https://github.com/facebook/Ax/issues/621) (accessed 2026-04-20)
- [Ray Tune — Search Space API](https://docs.ray.io/en/latest/tune/api/search_space.html) (accessed 2026-04-20)
- [Hyperopt — Defining search spaces](http://hyperopt.github.io/hyperopt/getting-started/search_spaces/) (accessed 2026-04-20)
- [ConfigSpace](https://github.com/automl/ConfigSpace) (accessed 2026-04-20)
- [NNI — Search Space Spec](https://nni.readthedocs.io/en/v2.2/Tutorial/SearchSpaceSpec.html) (accessed 2026-04-20)
- [AutoGluon — search space classes](https://auto.gluon.ai/) (accessed 2026-04-20)
- [Pydantic AI — structured output](https://ai.pydantic.dev/output/) (accessed 2026-04-20)
- [VisionForge — Pydantic + Optuna NAS framework](https://github.com/tomrussobuilds/visionforge) (accessed 2026-04-20)
- [Pydantic v2 — Fields concepts](https://pydantic.dev/docs/validation/latest/concepts/fields/) (accessed 2026-04-20)
- [Pydantic v2 — Unions / discriminated unions](https://docs.pydantic.dev/latest/concepts/unions/) (accessed 2026-04-20)
- [Claude Code — Extend with skills](https://code.claude.com/docs/en/skills) (accessed 2026-04-20)
- [Anthropic skills repo — claude-api SKILL.md](https://github.com/anthropics/skills/blob/main/skills/claude-api/SKILL.md) (accessed 2026-04-20)
- [VQ-Elites — arXiv:2504.08057](https://arxiv.org/abs/2504.08057) (accessed 2026-04-20)
- [PhaseNAS — arXiv:2507.20592](https://arxiv.org/pdf/2507.20592) (accessed 2026-04-20)
- [LLM-NAS — arXiv:2510.01472](https://arxiv.org/abs/2510.01472) (accessed 2026-04-20)
- [Enhancing LLM-Based NN Generation — arXiv:2512.24120](https://arxiv.org/abs/2512.24120) (accessed 2026-04-20)
- [RevoNAD — arXiv:2512.05403](https://arxiv.org/html/2512.05403) (accessed 2026-04-20)
- [LLMatic — arXiv:2306.01102](https://arxiv.org/abs/2306.01102) (accessed 2026-04-20)
