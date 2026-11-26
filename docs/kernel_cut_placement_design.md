# Kernel-Cut Placement DP Design

## 1. Baseline Strategy

The first correctness baseline partitions imported PT2 at every XPU source
operation/kernel boundary. Placement conversion is an explicit preparation
edge before the consumer kernel.

```text
Kernel -> output placement -> Transition -> input placement -> Kernel
```

The implementation may attach Transition to `prepare_inputs()` while retaining
it as a separate decision and cost in optimizer output.

Kernel cutting defines computation factors only. It does not define placement
domains.

## 2. Mapping-Induced Tensor Placement

Placement is a property of a logical tensor value, but its useful candidates
are induced by executable kernel mappings rather than generated from a blind
tensor/hardware Cartesian product.

For each kernel, the backend enumerates mapping candidates:

```text
KernelMappingCandidate
  = implementation recipe
  + compute-axis -> physical-axis bindings
  + operand memory/format contracts
```

Tensor access maps project one mapping into required input placements and
native output placements. The union of these projected placements, plus graph
ABI boundaries and reachable conversion targets, forms each tensor's actual
placement domain.

Kernels contribute feasibility/cost factors:

```text
K_k(P_input_0, ..., P_input_n, P_output_0, ..., P_output_m)
```

An incompatible tuple has infinite cost. A compatible tuple retains the
mapping candidate that induced it and is evaluated by the cost model.

If one consumer needs a converted view, that conversion creates a separate
materialization variable and transition factor:

```text
P_tensor -- T_conversion --> P_consumer_materialization
```

The original tensor placement remains unchanged and may be reused by another
consumer.

### 2.1 Projection Example: Dense

For `Y[M,N] = X[M,K] @ W[K,N]`, consider physical axes `row,col`.

```text
mapping: M -> row, N -> col

X[M,K] -> (row, none)
W[K,N] -> (none, col)
Y[M,N] -> (row, col), partial=None
```

If the reduction axis is sharded:

```text
mapping: M -> row, K -> col

X[M,K] -> (row, col)
W[K,N] -> (col, none)
Y[M,N] -> (row, none), partial=sum:col
```

Thus partial state is derived from compute/reduction semantics, not separately
guessed by the placement generator.

## 3. Graph Ownership

XPU's typed source partitioner owns kernel extraction. The optimizer does not
slice `SemanticProgram` manually. For a branch/join graph, generic DP retains
all live tensor placements until last use.

Example Dense-FFN:

```text
hidden -> Dense gate -> linear -> SiLU -> silu --+
   +----> Dense up   -> linear_1 ----------------+-> Mul -> mul -> Dense down
```

The imported kernel stages are:

```text
linear/contract
silu/map
linear_1/contract
mul/map
linear_2/contract
```

## 4. Search State

At each topological kernel boundary:

```text
State = all live tensor placement inventories + opaque backend artifacts
```

Branch values `silu` and `linear_1` coexist until `mul`. A joint consumer
candidate must prepare both inputs before evaluating Mul.

## 5. Search Edges

For every kernel, the optimizer reads the already declared tensor placement
domains and evaluates only contract-compatible tuples:

1. filter joint input placement tuples through the kernel contract;
2. evaluate placement preparation/transition;
3. filter output placement tuples through the kernel contract;
4. evaluate the fixed-boundary kernel through XPU;
5. update live state, validate joint capacity, and merge equal states.

Identity transition costs zero. Other transitions are admitted only with real
backend evidence.

## 6. Whole-Program Comparison

Kernel-cut DP is a correctness baseline, not automatically the final winner.
The session compares:

```text
whole-program recipe/mapping catalog
kernel-cut placement DP
```

Later fused-region candidates may be added between these two extremes.

## 7. Correctness Requirements

- each source operation appears exactly once;
- each logical tensor has one canonical placement identity across kernels;
- placement candidates are the canonical union of mapping-induced states, not
  independent per-consumer labels;
- every cross-kernel value has one producer and all consumers;
- original roots remain live through every reader;
- multi-input preparation is joint;
- output placement matches actual terminal custody;
- conversion is never inferred free;
- artifact/session identity is preserved;
- whole and kernel-cut candidates use the same mapping/recipe catalog when
  compared.

## 8. First Experiment

Run the tiny Dense-FFN PT2 with five kernel stages. Search the existing XPU
boundary catalog for every intermediate. Record:

- selected placement after every kernel;
- preparation and kernel latency;
- infeasible transitions and reasons;
- expanded/merged/peak labels;
- total kernel-cut time;
- whole-program best-known time;
- final selected execution kind.

Observed result on the tiny Dense-FFN PT2:

```text
whole-program best: 459 ns
mul two-segment DP: 481 ns
five-kernel DP:     695 ns
```

The kernel-cut path keeps `linear`, `silu`, `linear_1`, and `mul` in the
validated 16-way RSRAM shard. Its five kernel costs are
`[261, 3, 261, 3, 167]` ns.

## 9. Linear Composite Experiment

The primary mapping/transition experiment uses a linear graph:

```text
Dense 32->64 -> SiLU -> Dense 64->32
```

Observed baseline:

```text
whole core0:       784 ns
whole batch/query: 409 ns
cut at SiLU:       431 ns
three-kernel DP:   431 ns = 261 + 3 + 167
```

Unlike the branch/join FFN, no independent kernels are serialized. The 22 ns
gap therefore isolates boundary/independent-scheduling overhead more clearly.

## 10. Collective Ownership

Placement never changes without physical sub-operations. AllGather has three
different ownership modes:

```text
mapping intrinsic
  required by the kernel algorithm; always part of mapping

just-in-time preparation
  source placement does not satisfy mapping input contract;
  collective sub-ops and kernel sub-ops are lowered and scheduled together

retained materialization
  gathered result is published into DP inventory for reuse by later kernels
```

The first linear implementation targets just-in-time preparation:

```text
source placement
  -> typed AllGather sub-ops
  -> mapping sub-ops
  -> kernel
  -> native output placement
```

The cost is the makespan of one combined XPU physical program, not
`collective latency + kernel latency`. A gathered placement enters live DP
state only when XPU publishes retained terminal custody.

## 11. Mapping-Contract Experiment Status

Implemented on `experiment/mapping-contract-dp`:

- `KernelMappingContract` is the primary DP candidate;
- required input and output placements are projected per mapping plan;
- batch/query mappings remain distinct even when placements canonicalize;
- XPU mapping handles retain implementation key, execution group, group-axis
  bindings, axis shards, memory roles, and terminal output class;
- DP prepares current inputs to contract requirements and evaluates exactly the
  selected mapping plan;
- legacy boundary candidate APIs remain only as a compatibility path.

For the tiny linear chain, every kernel currently exposes:

```text
3 mapping modes
12 mapping contracts
3 activation placement states
1 parameter placement state
3 output placement states
```

The generic axis-domain report may contain more states than mapping-induced
domains. Only mapping-induced states enter executable contracts.

No just-in-time AllGather contract is currently emitted. The pinned catalog
has core0 mappings that consume one core-local complete value and batch/query
mappings that consume the existing shard; it does not expose an all-core
replicated-input mapping. Adding AllGather without such a consumer would create
unused replicas and is therefore rejected.

### Performance observation

The explicit mapping-contract Torch suite passes but currently takes about
570 seconds for three PT2 tests, versus under two minutes before every mapping
alternative became a first-class DP contract. Correctness is established, but
the experiment is not ready as the default path. Required follow-up:

- cache bound semantic/mapping preparation by `(segment, mapping_handle)`;
- reject contracts unreachable from the current live placement before XPU
  preparation;
- reuse schedule problems for contracts differing only in terminal boundary;
- add lower bounds and top-K scheduling after exact small-case validation.
