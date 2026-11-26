# PT2 Segment Placement Optimization Design

## 1. Decision

Use a saved `torch.export` PT2 program as the authoritative computation source.
The optimizer derives legal segmentation and placement candidates from the
imported graph, resolved hardware, and cost-model contracts.

```text
PT2 + concrete input shapes + hardware + runtime boundary facts
```

The placement optimizer owns graph segmentation, candidate generation,
placement conversion, live tensor state, and global dynamic programming. XPU
is only a semantic importer and cost model for a fixed segment boundary.

This avoids both undesirable extremes:

- users do not rewrite the PT2 graph as a second tensor/kernel YAML;
- XPU does not choose the global cross-segment placement path on behalf of the
  optimizer.

## 2. User Input

The ordinary request has only two required facts:

```yaml
schema_version: 2
source: artifacts/decoder_layer.pt2
hardware: A4E
```

The frontend derives:

- backend, source kind, and model ID;
- static input shapes and graph values from PT2;
- parameters, buffers, aliases, state, inputs, and outputs from XPU intake;
- default DRAM entry/return ABI from the runtime profile;
- physical axes, memories, and formats from resolved hardware;
- legal cut values and placement contracts from XPU;
- exact/beam mode from the candidate budget.

Dynamic sources accept one high-level scenario rather than every input shape:

```yaml
schema_version: 2
source: artifacts/decode_step.pt2
hardware: A4E
scenario: {batch: 32, query: 1, kv: 8192}
```

Raw shapes and engineering constraints are advanced fallbacks:

```yaml
advanced:
  input_shapes: {}
  initial_inventory: {}
  required_output_placements: {}
  search_mode: exact
  force_cuts: []
  forbid_cuts: []
```

Users do not normally repeat operation semantics, parameters, buffers,
aliases, state ports, recipe selections, cut values, candidate placements, or
boundary placements derivable from PT2, runtime profile, hardware, and XPU.

Initial and final placements are runtime facts, not optimization choices. The
standalone default is XPU's DRAM entry/return contract. An integrated runtime
may inject actual inventory without exposing it as ordinary user configuration.

## 3. XPU Intake

The XPU frontend reuses the existing source path:

```text
torch.export.load(path)
  -> import_exported_semantic_program(input_shapes)
  -> SemanticProgram + source facts
```

The original Python model is not executed. The imported source remains
authoritative for:

- tensor shapes, dtypes, views, offsets, and storage geometry;
- parameter, buffer, runtime-input, and state roles;
- aliases, mutations, appends, and returned values;
- producer/consumer relationships;
- reductions, contractions, maps, and other semantic operations;
- symbolic-shape specialization and source diagnostics.

## 4. Segmentation

Placement DP runs between segments, not necessarily between every semantic
sub-operation. The frontend discovers candidate cuts from typed source values.
A value is eligible only when XPU can prove:

- one authoritative producer;
- known consumers;
- complete value geometry;
- valid boundary custody;
- no unrepresented alias or mutation crossing the cut.

The segmenter avoids cuts with no useful placement alternative and cuts that
would break an authored fused region. Optional `force_cuts` and `forbid_cuts`
exist for debugging and deployment constraints, not ordinary operation.

The frontend partitions the imported graph into a topological segment DAG.
Each segment is stored privately as an XPU semantic handle. The public optimizer
sees only stable segment IDs, input/output tensor IDs, logical axes, dtypes, and
liveness.

Internal partition policies are:

```text
automatic          discover useful legal typed value cuts
source_operations  diagnostic source-operation boundaries
whole_program      one XPU call used as a baseline
```

The first production implementation should support `automatic` and
`whole_program`; `source_operations` remains a diagnostic mode.

## 5. Fixed-Boundary Cost Query

For one segment, the optimizer asks:

```text
segment handle
+ fixed input placements
+ input custody artifacts
+ requested output placements
```

The XPU backend then:

1. resolves the private `SemanticProgram` segment;
2. converts input placements into typed XPU boundary states;
3. enumerates compatible plans in the declared adapter recipe catalog;
4. schedules every admitted plan;
5. validates actual terminal custody against the requested placement;
6. returns the lowest observed latency, actual placements, evidence, and
   opaque output artifacts.

The result is deliberately described as:

```text
best known cost under fixed boundary placements
```

It is not automatically the absolute XPU minimum.

## 6. Optimality Contract

Optimality is reported in independent parts:

```text
axis-space exact or approximate
boundary-catalog exact
conversion-catalog exact
recipe-catalog exact
schedule exact or approximate
```

With the current greedy scheduler, a typical result is:

```text
boundary-catalog-exact
recipe-catalog-exact
schedule-approximate
```

This means every declared adapter candidate was evaluated, but neither all
possible XPU implementations nor the globally optimal schedule is claimed.

## 7. Placement DP

The generic DP state contains all live boundary tensors and their placement
inventory. For each segment:

```text
current live state
  -> optional input placement preparation
  -> fixed-boundary XPU segment evaluation
  -> actual output placement and artifacts
  -> last-use removal
  -> capacity validation
  -> equal-state merge
```

Preparation edges include, when supported by the backend:

```text
AllGather
ReduceScatter
AllReduce
Reshard/AllToAll
memory copy
local-format conversion
```

A successful preparation updates live state, so a converted value may be
reused by later segments. Unsupported conversion is infeasible, never free.

## 8. Search-Space Control

The optimizer must not expand:

```text
all memories x all axis mappings x all formats x all partial states
```

Candidates are generated lazily:

```text
current placement inventory
  -> current segment input contracts
  -> reachable conversion targets
  -> producer-native output contracts
  -> required graph boundary
```

The backend derives the candidate vocabulary from resolved hardware: physical
mesh axes, memory tiers, implementation-published local formats, and reduction
partial states. It intersects that vocabulary with producer/consumer contracts
and reachable conversion edges. The user does not enumerate placement space.
Search is controlled through:

More precisely, implementation mappings bind semantic compute axes to physical
axes. Operand access maps project those bindings into input/output tensor
placements; sharded reduction axes induce partial states. These projected
states form the placement catalog used by DP.

- tensor last-use removal;
- equality-based state merging;
- joint multi-input/multi-output candidates;
- shape and dtype filtering before XPU scheduling;
- conversion and segment-cost caching;
- exact mode for small graphs;
- explicitly approximate beam mode for large graphs.

## 9. Decoupling Boundary

The generic optimizer owns no XPU object. A private session binds imported
source and cost model:

```python
session = XpuOptimizationSession.from_request(request)
result = optimize(session.problem, session.cost_model)
```

The private session registry contains:

- loaded `ExportedProgram`;
- imported `SemanticProgram` and source facts;
- segment semantic objects;
- XPU hardware resolution;
- boundary and producer custody artifacts.

The generic `OptimizationProblem` contains only stable IDs and declarative
facts. XPU upgrades are localized behind `XpuOptimizationSession` and an
`XpuRuntimeFacade`.

## 10. Initial Delivery Scope

The first PT2-backed success case should be deliberately narrow:

1. load one saved BF16 PT2 graph;
2. specialize concrete input shapes;
3. automatically resolve one useful legal intermediate cut;
4. create two segments;
5. search DRAM complete versus one validated RSRAM placement;
6. require the final output in DRAM;
7. compare the DP result with whole-program XPU baseline;
8. emit segment latency, preparation cost, placements, selected recipe plan,
   evidence digests, and search statistics.

No row/col collective is exposed until XPU publishes a complete producer,
collective, terminal-custody, and consumer-handoff proof.

## 11. Non-Goals of the First Delivery

- reconstructing Torch operation semantics outside XPU;
- asking users to duplicate a PT2 graph or placement catalog in YAML;
- automatically cutting every semantic sub-operation;
- claiming an absolute XPU minimum;
- enabling every memory, format, and sharding combination;
- compressed loop optimization before invariant/carried state is explicit;
- synthesizing collective costs without typed XPU custody evidence.
