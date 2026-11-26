# Tensor-Axis Placement DP Design

## 1. Objective

The optimizer searches how each logical tensor axis is placed on a small set
of physical mesh axes, where data is resident, and how each local shard is
formatted. Device compilers and simulators remain cost models: they decide
whether a proposed kernel or placement-conversion edge is implementable and
return its cost and actual resulting state.

The core optimizer must not import XPU IR, recipe, scheduler, collective, or
topology types.

## 2. Workload Intake

Production XPU optimization starts from a saved `torch.export` program rather
than a second handwritten tensor/kernel graph. The ordinary request identifies
only source and hardware:

```yaml
schema_version: 2
source: artifacts/decoder_layer.pt2
hardware: A4E
```

Static shapes and graph facts come from PT2. Dynamic graphs accept a compact
scenario such as `{batch: 32, query: 1, kv: 8192}`. Raw shapes, boundary
inventory, search mode, and cut overrides are advanced fallbacks.

The XPU frontend owns:

```text
torch.export.load(path)
  -> XPU import_exported_semantic_program(input_shapes)
  -> SemanticProgram + source facts
  -> backend-neutral OptimizationProblem projection
```

The original Python module is not executed. PT2 source facts remain
authoritative for parameters, buffers, aliases, state ports, mutations,
symbolic-shape specialization, value views, and operation semantics.

### 2.1 Session Boundary

XPU semantic objects cannot be placed in public YAML or `FrozenValue`. A
backend session owns them in a private registry:

```python
session = XpuOptimizationSession.from_request(request)
problem = session.problem
cost_model = session.cost_model
result = optimize(problem, cost_model)
```

The public `KernelSpec` contains stable backend handles only. `XpuCostModel`
resolves those handles inside the same session. The optimizer core never
imports or serializes `SemanticProgram`, `BoundaryTensorState`, exported graph,
or source facts.

### 2.2 Graph Projection

The frontend projects only facts required by generic DP:

- stable tensor and kernel IDs;
- logical named axes and concrete specialized extents;
- dtype and role;
- producer/consumer graph and last use;
- graph input/output identity;
- alias, mutation, and state boundaries that affect liveness;
- optimization cut boundaries.

It does not project recipe IDs, mapping modes, scheduler options, physical
tasks, or XPU memory paths into the generic graph.

### 2.3 Automatic Optimization Boundaries

One PT2 graph may contain many semantic sub-operations. The frontend discovers
legal cuts from complete typed source values and removes cuts that have no
useful placement alternative or would break an authored fused region.

Internal policies are:

```text
automatic          discover useful legal typed value cuts
source_operations  diagnostic source-operation boundaries
whole_program      one cost-model call, no internal placement DP
```

XPU must prove that each cut exposes complete typed values with valid producer
and consumer custody. Optional forced/forbidden cuts are engineering
constraints, not required user placement decisions.

## 3. Placement Model

For a tensor with logical axes `A0..An`, placement is:

```text
Placement = Memory x AxisPlacement x PartialState x LocalFormat
```

`AxisPlacement` maps each logical axis to either no physical sharding or one
physical mesh axis. The initial physical mesh vocabulary is supplied by the
cost model and is normally:

```text
row, col
```

For a rank-two tensor, injective row/col mappings are:

```text
(none, none)
(row,  none)
(col,  none)
(none, row)
(none, col)
(row,  col)
(col,  row)
```

One physical mesh axis cannot shard two logical axes in the same placement.
Shape divisibility and uneven-shard support are cost-model constraints.

The generic generator accepts physical-axis names as data. It does not know
that XPU has row or col axes.

Placement domains are assembled per logical tensor from the canonical union of
kernel-mapping projections. Tensor geometry, dtype/role, resolved hardware,
compute-axis bindings, operand access maps, memory roles, and local-format
contracts all participate. Different kernels may induce candidates for the
same tensor, but equal physical states canonicalize to one placement identity.

The generic mathematical row/col generator is a validation ceiling and a tool
for checking mapping coverage; it is not eagerly injected into DP. Only states
induced by an executable mapping, required by an external ABI, or reachable by
a proven conversion become candidates.

## 4. Two Kinds of DP Edge

The state remains all live tensors and their placements. The DP admits two
edge kinds before each kernel:

```text
placement preparation edge
kernel execution edge
```

A preparation edge may represent:

```text
shard -> replicated       all-gather
replicated -> shard       local slice or scatter
shard(A) -> shard(B)      reshard or all-to-all
partial -> complete       all-reduce
partial -> shard          reduce-scatter
memory A -> memory B      copy
format A -> format B      format conversion
```

The core does not name these operations. It requests a target input placement
tuple and asks the cost model to evaluate the joint preparation.

## 5. Cost-Model Contract

The backend-neutral extension is:

```python
input_candidates(kernel, tensors, current_inputs)
    -> tuple[InputPlacementCandidate, ...]

prepare_inputs(
    kernel,
    tensors,
    current_inputs,
    input_artifacts,
    requested_inputs,
) -> InputPreparationCost
```

`InputPreparationCost` returns feasibility, latency, actual prepared input
placements, backend metrics/evidence, and opaque per-input artifacts.

Backends without explicit preparation return one identity candidate at zero
cost. Existing kernel evaluation remains unchanged.

## 6. Reuse and Hoisting

Preparation changes the placement of a live tensor in the DP state. Therefore
the converted placement remains available to every later consumer until last
use. An all-gather before the first of several consumers is naturally paid
once and reused.

For an unrolled loop this already compares:

```text
all-gather once before first consumer
versus
retain sharding and prepare independently at later consumers
```

A compressed loop requires explicit region semantics:

```text
trip_count
invariant inputs
loop-carried values
iteration-local values
```

That extension is a later milestone. The optimizer must not multiply or
amortize collective cost without this region ownership.

## 7. Candidate Construction

The optimizer never creates the full product of memory, axis placement,
partial state, and format. The cost model constructs candidates lazily:

```text
current input placement
  -> kernel accepted input contracts
  -> reachable preparation edges
  -> producer-native output contracts
  -> required graph boundary placement
```

Every admitted conversion must include real communication, temporary storage,
capacity, dependency, and schedule cost. Missing conversion evidence means the
edge is infeasible, not free.

## 8. Correctness Scope

Exactness is reported separately:

- axis-space exact: every injective mapping over the declared physical axes is
  generated;
- boundary-catalog exact: every backend-admitted placement is considered;
- conversion-catalog exact: every declared preparation implementation is
  evaluated or rejected;
- recipe-catalog exact: every declared kernel implementation is evaluated or
  rejected;
- schedule approximate/exact: determined by the backend scheduler.

This does not claim global optimality outside declared catalogs.

## 9. Delivery Steps

1. Add the schema-v2 request and backend session abstraction.
2. Add XPU Torch-export intake using its existing saved-PT2 importer.
3. Discover legal typed cuts and project the resulting segments into
   `OptimizationProblem`.
4. Add and test the generic logical-axis/physical-axis mapping generator.
5. Add backend-neutral input preparation candidates and results.
6. Update the DP so prepared input placement persists in the live state.
7. Preserve preparation decisions and evidence in the result.
8. Add an analytical collective backend proving one-time preparation reuse.
9. Add XPU conversion edges only where pinned XPU publishes typed collective
   custody, capacity, and timing evidence.
10. Add compressed loop regions only after invariant/carried ownership is
   explicit.

## 10. First Success Case

Use a rank-two tensor initially sharded on `row`, read by two later kernels.
The cost model offers:

```text
keep row shard: kernel cost 80 per consumer
all-gather to replicated: preparation 30, kernel cost 20 per consumer
```

The DP must choose:

```text
30 + 20 + 20 = 70
```

instead of:

```text
80 + 80 = 160
```

and the result must contain exactly one preparation decision.

## 11. Implementation Status

Implemented:

- generic injective logical-axis/physical-axis mapping generation;
- backend-neutral joint input placement candidates;
- explicit input preparation cost, metrics, evidence, and artifacts;
- prepared placement persistence in the live DP state;
- decision reporting for original and prepared inputs;
- deterministic AllGather reuse example with total cost `30 + 20 + 20 = 70`;
- full regression of the existing XPU kernel-placement path.

Not yet exposed by `XpuCostModel`:

- standalone shard-to-replicated preparation;
- row/col reshard and all-to-all;
- partial-to-complete reduction;
- compressed loop regions.

Not yet implemented in workload intake:

- schema-v2 request parsing;
- XPU optimization session;
- saved-PT2 loading in this repository;
- semantic cut projection.

Pinned XPU can lower and schedule a typed 16-member ring AllGather, but its
standalone lowered program does not itself publish the producer splice and
terminal custody required for a later independent kernel. The adapter will not
expose that conversion until the real producer chunks, collective tasks,
completion storage, and consumer handoff form one validated artifact.
