# Backend-Neutral Tensor Placement Search Design

> The XPU revision references in this design describe the historical 2.6.6
> private adapter. See `xpu_2_7_migration_zh.md` for the active public API.

## 1. Purpose

This repository implements global tensor placement optimization across kernel
boundaries. The optimizer is backend-neutral. XPU is the first cost-model
plugin, pinned at commit `2a6d3a74`; it is not part of the optimizer's domain
model and the original XPU repository is not modified.

Production workload intake is backend-owned. For XPU, the preferred source is
a saved `torch.export` PT2 program plus concrete `input_shapes`. XPU imports
that source into its semantic IR and an `XpuOptimizationSession` projects only
the generic tensor graph needed by this optimizer. Users do not duplicate the
PT2 graph in handwritten tensor/kernel YAML.

The optimizer must answer two different questions:

1. What observable physical state should each live tensor retain between
   kernels?
2. Given fixed input and output boundary states, what cost and actual outputs
   does the selected cost model return for the current kernel?

These questions form two nested searches. The second search is an internal
implementation detail of a cost model; other backends may answer the same
query without recipes or a scheduler:

```text
outer placement DP
  -> fixed input/output boundary request
     -> cost-model evaluation
        -> best transition cost and actual output state
```

The outer search minimizes the sum of transition costs over the graph. The
inner search minimizes the cost of one transition under fixed boundary
constraints.

## 2. Ownership Boundaries

### 2.1 Placement DP owns

- live tensor state across kernel boundaries;
- placement-candidate selection through an independent search-space interface;
- tensor last-use removal;
- equality-based state merging;
- cumulative latency and decision history;
- global selection across the complete kernel sequence;
- optional capacity-aware state feasibility and proven pruning.

### 2.2 Placement search space owns

- logical tensor-domain to physical-axis binding enumeration;
- reverse input-placement candidates implied by consumer bindings;
- joint output placement candidates for each kernel boundary;
- canonical, hashable placement identity used by the outer DP.

The search space is passed to `optimize()` independently from the cost model.
It does not enumerate XPU recipe IDs or scheduler plans.

### 2.3 Cost-model backend owns

- device-specific feasibility and capacity checks;
- the best available cost under fixed input and requested output placements;
- actual output placements, metrics, diagnostics, evidence, and optimality
  classification;
- any backend-private inner search and evaluation cache.

The optimizer treats `Placement.attributes`, backend metrics, and evidence as
opaque values. It may compare placement identity and accumulate returned cost,
but it must not interpret XPU memory names, layouts, recipe IDs, scheduler
options, or hardware topology.

### 2.4 XPU cost-model plugin owns

- lowering `KernelSpec` into an XPU `SemanticProgram`;
- conversion between public `Placement` and XPU `BoundaryTensorState`;
- translating fixed axis placements into compatible XPU mappings;
- discovery and filtering of XPU implementation recipes behind that boundary;
- construction of complete recipe plans, including required conversions;
- invocation of XPU mapping and scheduling;
- projection of actual XPU outputs back into canonical placements;
- evidence, diagnostics, revision identity, and evaluation caching.

These are private implementation details of `XpuCostModel`. Neither
`optimizer.py` nor the public optimization problem schema imports XPU types.

### 2.5 Vendored XPU owns

- authored implementation semantics;
- device capability and mapping validation;
- tile, feed, bank, movement, and local buffer choices represented by recipes;
- physical task construction;
- resource, dependency, storage, and scheduling feasibility;
- latency for a concrete implementation plan.

The DP must not independently reproduce XPU mapping or scheduling logic. A
different cost model can replace XPU by implementing the same public backend
contract.

## 3. Public Search And Cost Contracts

The core receives the search space and cost model as separate objects:

```python
class PlacementSearchSpace(Protocol):
    @property
    def identity(self) -> str: ...

    def transition_candidates(
        self,
        kernel: KernelSpec,
        tensors: Mapping[str, TensorSpec],
        input_placements: Mapping[str, Placement],
    ) -> tuple[PlacementTransition, ...]: ...


class KernelCostModel(Protocol):
    @property
    def identity(self) -> str: ...

    def prepare_inputs(
        self,
        kernel: KernelSpec,
        tensors: Mapping[str, TensorSpec],
        input_placements: Mapping[str, Placement],
        input_artifacts: Mapping[str, object],
        requested_input_placements: Mapping[str, Placement],
    ) -> InputPreparationCost: ...

    def evaluate(
        self,
        kernel: KernelSpec,
        tensors: Mapping[str, TensorSpec],
        input_placements: Mapping[str, Placement],
        input_artifacts: Mapping[str, object],
        requested_output_placements: Mapping[str, Placement],
    ) -> TransitionCost: ...

    def validate_live_state(
        self,
        tensors: Mapping[str, TensorSpec],
        placements: Mapping[str, Placement],
        artifacts: Mapping[str, object],
    ) -> bool: ...
```

Neither contract exposes recipes, semantic programs, hardware objects, or
schedulers. The search space describes axis placements; the cost model may use
analytical formulas, measurements, a compiler, simulation, or nested mapping
search to evaluate one fixed boundary request.

The optimizer requires only these behavioral guarantees:

- candidate output maps cover exactly the kernel outputs;
- prepared input maps cover exactly the kernel inputs;
- placement values have stable equality and hashing semantics;
- feasible evaluations return every kernel output;
- latency is nonnegative and comparable within one optimization run;
- backend identity and evidence change when executable cost semantics change;
- all backend-private conversions required by a preparation or kernel
  transition are included in its returned cost.

Successful input preparation updates the live tensor placement before kernel
execution. The updated placement remains visible to later consumers until the
tensor's last use, so a conversion such as AllGather may be paid once and
reused without embedding collective semantics in the optimizer core.

`TransitionCost` may also return opaque per-output backend artifacts. The DP
carries the artifacts belonging to its winning label and passes them back when
the corresponding tensor is consumed. Artifacts are not placement identity,
are not interpreted by the core, and do not prevent equal placement states
from merging. They hold backend proof or prepared state, such as an XPU
producer pipeline required to validate distributed handoff custody.

## 4. Search Model

For kernel `k`, live input placement state `s`, and requested output placement
`o`, the backend-neutral transition cost is:

```text
C_backend(k, s, o) = backend.evaluate(k, s, o)
```

The core requires the returned transition to include all work necessary to
consume `s` and produce the reported actual outputs. It does not define how a
backend obtains that value.

For `XpuCostModel`, one private implementation of this query is:

```text
C_xpu(k, s, o) = min latency(k, s, o, r, q)
                 over compatible recipe plans r and schedules q
```

subject to XPU-private constraints:

- semantic, dtype, shape, and hardware compatibility;
- consumption of the fixed input boundary state;
- production of the requested output boundary state;
- all required materializations and conversions being represented and costed;
- resource, capacity, dependency, and lifecycle feasibility.

The outer DP is unchanged for any backend and computes:

```text
min sum C(kernel_i, input_state_i, output_state_i)
```

and merges paths only when their future-observable live tensor states are
equal. Optional backend-neutral `required_output_placements` constrain final
winner selection without restricting intermediate placement exploration. Any
final conversion required to meet that boundary remains an ordinary costed
backend transition.

## 5. Placement Search Space

### 5.1 Core/backend decoupling

To the optimizer core, a placement is an opaque backend-owned value. The core
may hash it, compare it for equality, retain it in a live state, and pass it
back to the same cost model. The core must not inspect memory names, mesh axes,
partial states, or local formats. Consequently, changing XPU placement syntax
does not change the DP algorithm or public cost-model protocol.

The XPU cost-model plugin defines a placement as exactly three physical
dimensions:

```text
XpuPlacement = MemoryPlacement x ShardingSpec x LocalFormat
```

### 5.2 Memory placement

Memory placement says where each rank/core-local shard is resident:

```text
memory.tier:
  dram | asram | wsram | rsram

memory.owner:
  global | a concrete rank/core/member identity
```

Memory does not imply replication or sharding. The same shard specification
may be materialized in DRAM or RSRAM, and the same memory tier may contain a
complete replica, a spatial shard, or a partial reduction result.

### 5.3 Sharding specification

Sharding describes two levels of tensor partitioning plus mathematical
completion state. For a rank-`R` tensor, both placement tuples have length
`R`:

```text
rank_placement[d]:
  null   -> tensor dimension d is not partitioned by rank
  rank   -> tensor dimension d is partitioned over ranks

core_placement[d]:
  null   -> tensor dimension d is not partitioned by a core-mesh axis
  core   -> tensor dimension d is partitioned over XPU's flattened core group
  x      -> tensor dimension d is partitioned over mesh columns
  y      -> tensor dimension d is partitioned over mesh rows

partial_state:
  null | sum:rank | sum:core | sum:x | sum:y
```

For `X[M,H]`, `core_placement=("y","x")` means each member of a 4x4
core mesh stores an `[M/4,H/4]` spatial shard. `partial_state="sum:x"`
means the current values still require a reduction along mesh x; it is not
equivalent to an ordinary complete spatial shard.

The memory owner identifies where unsharded or replicated data actually
exists. For example, an all-null core placement with owner `cluster_r0c0`
means one complete copy at core0, not an invented copy on every core.

### 5.4 Local format

Local format describes the byte/element arrangement inside one local shard:

```text
row_major | column_major | zz | attention_tile | packed_weight
```

Format parameters are part of placement identity when they affect direct
consumption, conversion cost, capacity, or kernel performance. `contiguous`
is not used as a substitute for a physical format; the current validated
format is explicitly `row_major`. The XPU adapter currently lowers this
validated format to its internal `TensorView.layout="contiguous"`; that IR
spelling does not leak into the backend-neutral placement schema.

Concrete task IDs, recipe IDs, scheduler timestamps, temporary allocation IDs,
and evidence digests are execution facts rather than placement dimensions.
Allocation extent or alignment joins placement identity only when it changes
future feasibility and cannot be derived from the tensor and format.

### 5.5 Current validated placements

The first implementation admits three rank-two XPU placements:

```text
DRAM complete value:
  memory         = {tier: dram, owner: global}
  rank placement = (null, null)
  core placement = (null, null)
  partial state  = null
  local format   = row_major

Core0 RSRAM complete value:
  memory         = {tier: rsram, owner: cluster_r0c0}
  rank placement = (null, null)
  core placement = (null, null)
  partial state  = null
  local format   = row_major

All-core RSRAM M-sharded value:
  memory         = {tier: rsram, owner: all_cores}
  rank placement = (null, null)
  core placement = ("core", null)
  partial state  = null
  local format   = row_major
```

The third placement uses the flattened 16-member `core` execution-group axis
authored by XPU's `all_cores_batch` mapping. It is not renamed to x or y. One
logical DP placement is backed by 16 per-member XPU `BoundaryTensorState`
values whose `PhysicalShardPlacement` slices prove non-overlapping full
coverage. The producer pipeline proof is carried as a backend-opaque artifact
and reconciled against each consumer's actual physical readers.

### 5.6 Correct candidate construction

The conceptual space is `Memory x Sharding x LocalFormat`, but the cost model
must not materialize its unrestricted Cartesian product. It constructs only
reachable placements:

```text
producer-native placements
  union placements reachable by an explicit costed conversion
  intersect placements accepted by an actual downstream kernel contract
  union required graph boundary placements
```

The search space derives input and output axis placements from tensor domains.
A Dense consumer may reverse-project a row-sharded output binding onto its
activation input; a pointwise consumer normally preserves the same spatial
binding. Device support for those requests remains a cost-model fact.

A candidate is admitted only when the XPU plugin can prove all of:

- tensor rank agrees with rank/core placement tuple lengths;
- each rank/core mesh axis is bound consistently;
- tensor extents are divisible or have an authored uneven-shard rule;
- partial state is accepted or an explicit reduction is included;
- local format is directly consumable or a conversion is included;
- the memory owner and member set exist in resolved hardware;
- all required movement, resharding, reduction, and format conversion is
  included in the transition cost.

### 5.7 Joint placement transitions

One axis-binding assignment jointly derives input requirements and outputs:

```python
transition_candidates(
    kernel, tensors, current_inputs
) -> tuple[PlacementTransition, ...]
```

Each transition contains `required_inputs`, `produced_outputs`, and its binding
description. Input requirements are not inferred in a later DP pass. This
keeps coupled axis constraints in the outer search without exposing XPU
recipes. The cost model performs final feasibility checks for:

- outputs requiring a common shard or execution group;
- shared memory capacity;
- multi-output recipes that choose all output layouts together;
- output combinations that cannot be materialized simultaneously.

Mapping alternatives that project to the same fixed tensor placements are not
separate DP states. XPU evaluates them internally and returns their minimum
cost.

### 5.8 Canonicalization

Physically symmetric placements should be represented by a canonical class,
such as `local_member/rsram`, until concrete member identity affects routing,
capacity, or ownership. Canonicalization must never merge placements whose
future feasibility or cost differs.

### 5.9 Capacity

Per-tensor placement feasibility is insufficient. All live tensors in a DP
state may overlap in lifetime and compete for the same memory.

The current capacity model tracks, per resolved memory instance:

- resident bytes;
- allocation extent when larger than logical storage;
- required alignment;
- rank/core shard slices and member count;
- live lifetime derived from graph last use.

For the validated A4E placements, a core0 complete value charges its full
storage to `cluster_r0c0/rsram`; a 16-way `core` shard charges one sixteenth to
each member RSRAM. Mixed live values are summed before the DP state is
admitted, using capacities read from the pinned hardware snapshot. This check
also includes live tensors not consumed by the current kernel.

If fragmentation, named slots, bank conflicts, or inventory ownership cannot
be represented soundly by this summary, the state must later include an
opaque XPU resource-ledger identity. Capacity must not be treated as free.

## 6. XPU-Private Recipe Search Space

This entire section describes only `XpuCostModel` internals. Recipe concepts
must not appear in the optimizer protocol or influence core state handling.

### 6.1 Recipe meaning

A recipe is an authored XPU implementation choice for semantic work. It may
select function units, mappings, layouts, feeds, movement, local buffers,
fusion, and pipeline behavior. A recipe is not a tensor placement.

A complete inner candidate is a recipe plan rather than one recipe string:

```text
compute recipe
parameter recipe selections
pointwise/reindex selections when owned by the same SemanticProgram
mapping mode
required boundary conversions
relevant composition and admission options
```

Recipe IDs and their internal options are recorded in transition evidence, not
in DP state. When a recipe produces a genuinely downstream-observable format,
that format is represented as a placement layout or quantization dimension.

### 6.2 Discovery

For each semantic operation, discover implementations registered in the
resolved XPU hardware mapping policy. If XPU has no stable enumeration API, a
small adapter catalog may index validated recipe IDs, but every indexed entry
must be resolved and checked against the pinned hardware policy before use.

The initial Dense and pointwise catalog is limited to validated BF16 paths:

```text
GENERIC_BF16_KMAJOR_DENSE
GENERIC_BF16_KMAJOR_DENSE_BSHARD
GENERIC_FORMULA_POINTWISE
GENERIC_FORMULA_POINTWISE_BSHARD
```

Both `all_cores_batch` and `all_cores_query` are evaluated when they produce
the same validated flattened-core placement. For the current rank-two Dense
and unary pointwise semantics, XPU binds both modes to the first/output-outer
axis; the optimizer therefore treats them as competing recipe plans for one
placement, not as invented axis-0 and axis-1 placements.

SUMMA, packed layouts, FP8, multi-card mappings, and complex parameter
placement are added only after the first end-to-end path is validated.

### 6.3 Static filtering

Before invoking the scheduler, filter recipe plans by facts that do not require
physical scheduling:

- semantic kind and operation contract;
- input, output, and accumulator dtype;
- tensor geometry and native-shape requirements;
- activation, parameter, state, and runtime-input roles;
- shard divisibility and mapping availability;
- hardware capabilities;
- ability to consume each input placement;
- ability to produce or legally convert to each requested output placement.

Every rejection must have a stable diagnostic reason. Silent fallback is not
allowed.

### 6.4 Boundary conversion is part of the plan

A recipe that does not natively produce the requested output may remain a
candidate when a legal conversion exists. The conversion is included in the
same evaluated plan and pays its real movement, storage, dependency, and
scheduling costs.

For example:

```text
core0 Dense -> core0 RSRAM complete value -> scatter ->
per-member RSRAM with core_placement=("y",null)
```

must be compared fairly with:

```text
row-sharded Dense -> per-member RSRAM with core_placement=("y",null)
```

No boundary conversion may be assumed free.

### 6.5 Coupled selection only

Recipe choices are combined only when they jointly determine one
`SemanticProgram` physical graph. Separate DP kernels do not have their recipe
spaces multiplied together. Fusion or shared materialization within one
semantic program is a coupled inner choice and must be evaluated jointly.

## 7. XPU-Private Lazy Joint Search

Placement and recipe spaces are generated together rather than independently:

```text
current input placement
  -> semantically and physically consumable recipes
  -> native output placements
  -> legal optional conversions
  -> canonical DP output placements
```

This forms a graph whose nodes are boundary placements and whose edges are
XPU recipe plans:

```text
Placement -- RecipePlan --> Placement
```

The outer DP searches across placement nodes. The inner evaluator finds the
lowest-cost compatible edge for a fixed pair of boundary nodes. This avoids
forming `all placements x all recipes x all schedules`.

## 8. Completeness and Optimality

Completeness is scoped and reported, never implied globally.

### 8.1 Boundary completeness

`boundary-catalog-exact` means all placements in the declared, versioned
boundary catalog were enumerated. It does not claim that every imaginable
hardware state is represented.

### 8.2 Recipe completeness

`recipe-catalog-exact` means every recipe plan in the declared recipe catalog,
compatibility rules, and pinned XPU revision was evaluated or rejected with a
recorded proof. It does not claim that the adapter catalog already exposes
every authored XPU implementation family.

### 8.3 Schedule optimality

- `schedule-exact`: the scheduler provides an applicable optimality guarantee;
- `schedule-approximate`: greedy or another heuristic produced the result;
- `schedule-unknown`: no defensible guarantee is available.

An exact outer DP with approximate transition costs is not globally exact. The
final result reports all three levels independently.

### 8.4 Pruning modes

The implementation supports three explicit modes:

1. `exact`: merge only identical future-observable states;
2. `pareto`: additionally apply backend-proven dominance relations;
3. `beam`: retain a bounded number of states and report approximation.

Beam search is never presented as exact. A placement may be dominated only
when its future feasible consumer set and all relevant future costs are proven
no better than another state.

## 9. Evaluation Cache

XPU evaluation is cached by a stable key containing:

```text
XPU revision
hardware digest
SemanticProgram digest
canonical input placements
canonical requested output placements
recipe catalog version
scheduler and scheduler options digest
```

The cached value contains the complete `TransitionCost`, selected recipe plan,
actual output placement, evidence, and optimality classification. Cache identity
must change whenever executable semantics or search policy changes.
Backends expose cache entries, hits, and misses through optional
backend-neutral `cost_model_stats`; the optimizer does not interpret them.

## 10. Initial End-to-End Case

The first validation graph is:

```text
BF16 Dense -> GELU or SiLU -> BF16 Dense
```

Initial placement choices are:

```text
global DRAM / rank=(null,null) / core=(null,null) / row_major
core0 RSRAM / rank=(null,null) / core=(null,null) / row_major
per-member RSRAM / rank=(null,null) / core=("core",null) / row_major
```

The third state is currently implemented for rank-two tensors whose first
dimension is divisible by 16.

The case must demonstrate that:

- a producer can return a real XPU boundary state;
- a consumer can consume that returned state without an invented reload;
- DRAM materialization is charged when selected;
- native and converted outputs are compared fairly;
- a locally fastest intermediate path can lose after downstream costs;
- equal live placement states merge correctly;
- recipe identity does not leak into DP state;
- the winning path is reproducible from evidence.

## 11. Implementation Layout

```text
src/tensor_placement_optimizer/
  backend.py
  model.py
  optimizer.py
  backends/
    analytical.py
    xpu/
      __init__.py
      cost_model.py
      semantic.py
      placement.py
      catalog.py
      recipes.py
      evaluator.py

tests/
  test_optimizer.py
  test_xpu_semantic.py
  test_xpu_placement.py
  test_xpu_recipe_selection.py
  test_xpu_integration.py
```

The core modules import only `KernelCostModel` and public model values. The XPU
package composes its private components and exposes only `XpuCostModel`; it
must not become a monolithic implementation of semantic lowering, catalog
construction, evaluation, and caching.

The request-local evaluation cache currently lives in `cost_model.py`.

## 12. Delivery Plan

### Milestone 1: backend contract

- use kernel-level joint boundary candidates;
- preserve the analytical backend as an exact behavioral baseline;
- test input-dependent and multi-output candidate generation.

Acceptance: existing DP behavior remains unchanged, and invalid output
combinations are never expanded by the outer DP.

### Milestone 2: one real Dense transition

- lower one supported BF16 `matmul` `KernelSpec` to XPU semantics;
- validate one DRAM input and DRAM output boundary;
- run the pinned XPU mapping and scheduler;
- return real latency, actual output placement, and evidence.

Acceptance: no synthetic timing path is used, and the result is reproducible
under XPU revision `2a6d3a74`.

### Milestone 3: placement conversion

- implement canonical `Placement` to `BoundaryTensorState` conversion;
- implement the reverse projection;
- validate DRAM and RSRAM round trips and lifecycle evidence.

Acceptance: every generated XPU boundary state passes XPU validation and can
be consumed by the next kernel.

### Milestone 4: inner recipe selection

- discover or index the initial BF16 recipe set;
- apply static compatibility filtering;
- schedule every compatible plan;
- select the minimum latency result;
- report candidate and rejection statistics.

Acceptance: the selected result equals an explicit comparison of all declared
compatible recipe plans.

### Milestone 5: real two-level DP

- run Dense, pointwise activation, and Dense as separate DP kernels;
- search DRAM, RSRAM/core0, and RSRAM/batch-shard boundaries;
- use actual returned placements as subsequent inputs.

Acceptance: the optimizer demonstrates a downstream-dependent global choice
and reports the complete winning path.

### Milestone 6: scale and soundness

- add stable evaluation caching;
- add joint live-state capacity validation;
- canonicalize proven hardware symmetries;
- add explicit exact, Pareto, and beam modes;
- extend recipe and placement catalogs one validated family at a time.

Acceptance: every optimization result reports search coverage, cache behavior,
pruning mode, and optimality classification.

## 13. Required Result Diagnostics

Core diagnostics are backend-neutral:

```text
cost-model identity
expanded DP transitions
peak live DP states
merged and infeasible transitions
evaluation cache hits and misses, when supplied by the backend
requested and actual output placements per kernel
backend evidence digest and optimality classification
deduplicated infeasible-transition diagnostics, prefixed by kernel identity
```

The XPU cost model additionally exposes:

```text
XPU revision and hardware digest
placement and recipe catalog versions
boundary candidates generated
recipe plans discovered and statically rejected
recipe plans scheduled and infeasible
selected recipe plan per kernel
boundary, recipe, and schedule optimality levels
```

These diagnostics are part of correctness. Without them, a small search space,
silent fallback, or approximate scheduler result can be mistaken for a global
optimum.

## 14. Non-Goals for the First Version

- searching every XPU recipe family;
- FP8 and quantized boundary state;
- multi-card topology and communication optimization;
- dynamic-shape placement policies;
- arbitrary persistent parameter placement;
- bank-accurate DP state;
- heuristic pruning presented as exact;
- compatibility support for XPU revisions other than `2a6d3a74`.

The first objective is a narrow, real, auditable end-to-end path. Search-space
expansion follows only after this path establishes correct boundary semantics.
