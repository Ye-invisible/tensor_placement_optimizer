# PT2 Intake and Segment Placement Experiment Plan

> This document preserves the 2.6.6 intake experiment. Current 2.7.0
> placed-block integration details are in `xpu_placed_block_provider_zh.md`.

## 1. Purpose

Validate that a saved Torch-export graph can be imported through XPU, segmented
automatically at legal typed values, and optimized by the backend-neutral
placement DP without asking the user to provide intermediate placements.

The ordinary fixture request is only:

```yaml
schema_version: 2
source: third_party/xpu-simulator/examples/pytorch/sources/kimi_k3/dense_ffn.pt2
hardware: A4E
```

The fixture is static at batch 32, so no scenario or shape override is needed.

## 2. Fixed Fixture

Use the pinned XPU fixture:

```text
third_party/xpu-simulator/examples/pytorch/sources/kimi_k3/dense_ffn.pt2
```

Observed source facts:

```text
user input: hidden [32,7168] BF16
parameters:
  gate_proj.weight [4224,7168]
  up_proj.weight   [4224,7168]
  down_proj.weight [7168,4224]
output: linear_2 [32,7168] BF16

semantic operations:
  linear/contract
  silu/map
  linear_1/contract
  mul/map
  linear_2/contract
```

The graph contains a branch and join, so it exercises more than a linear chain.

## 3. Environment Gate (E0)

Required in one environment:

```text
Python >= 3.11
Torch capable of torch.export.load for the fixture
PyYAML
pinned XPU source 2a6d3a74
```

Pass conditions:

- PT2 loads without executing the original Python module;
- XPU imports exactly five semantic operations;
- source facts report three parameters, one user input, and one user output;
- a whole-program A4E schedule completes.

Current machine observation:

- default Python 3.12 has no Torch;
- an existing Torch 2.14 environment uses Python 3.10;
- Python 3.10 can load/import the PT2 but cannot parse the complete pinned XPU
  scheduling path, which requires the project's Python 3.11+ runtime.

Therefore E0 scheduling is pending a single compatible environment. Semantic
intake facts above have already been verified read-only.

Environment provisioning should use a CPU-only Torch index or the team's
existing XPU development environment. Installing the default PyPI CUDA build
is unnecessary for source import and simulation and should be avoided.

## 4. Whole-Program Baseline (E1)

Run the unsegmented imported graph with:

```text
hardware: A4E
input hidden: DRAM
output linear_2: DRAM
scheduler: greedy
mapping plans: every declared adapter candidate
```

Record:

- latency and selected plan;
- operation and physical task counts;
- input/output terminal custody;
- peak memory by pool;
- evidence and catalog versions.

This is a comparison baseline, not the expected lower bound.

## 5. Automatic Cut Discovery (E2)

Discover candidate cuts from imported produced values:

```text
linear
silu
linear_1
mul
linear_2
```

For each value, record acceptance or rejection and proof:

- complete typed geometry;
- authoritative producer;
- all consumers known;
- no unsafe alias/mutation crossing the cut;
- valid XPU boundary projection;
- at least two reachable placement alternatives or a required graph boundary.

Expected useful primary cut:

```text
mul
```

It creates:

```text
segment 0: gate/up projections + SiLU + multiply
segment 1: down projection
```

Branch-local cuts may be retained only if the segment DAG and simultaneous
live values are represented correctly.

## 6. Two-Segment Placement Search (E3)

Search only backend-published placements for `mul`; initially:

```text
global DRAM complete row-major
one validated resident RSRAM form
```

Require final `linear_2` in DRAM. Compare:

```text
segment 0 output DRAM -> segment 1 input DRAM
segment 0 output RSRAM -> segment 1 consumes resident state
```

Pass conditions:

- both paths are costed through XPU fixed-boundary queries;
- actual output custody matches the claimed placement;
- conversion and handoff costs are not omitted;
- DP result equals the explicit minimum of evaluated paths;
- whole-program baseline and segmented result are reported separately.

No claim is made that segmentation must beat the whole-program result, because
whole-program fusion may legitimately be faster.

## 7. Search-Space Experiment (E4)

Measure candidate growth for:

```text
DRAM/RSRAM only
+ flattened-core shard
+ generic row/col mathematical axis mappings
```

For every DP layer record:

- input preparation candidates;
- output boundary candidates;
- statically rejected candidates;
- XPU evaluations;
- infeasible evaluations;
- merged labels;
- peak labels;
- cache hits/misses;
- wall-clock evaluation time.

Pass conditions:

- XPU scheduling is invoked only after contract/reachability filtering;
- generic row/col mappings without XPU evidence remain infeasible and do not
  silently become flattened-core placements;
- exact mode remains tractable for the two-segment fixture.

## 8. Correctness Controls

For each accepted transition verify:

- input artifacts belong to the same backend/session identity;
- actual terminal views exactly cover requested tensor geometry;
- physical member/shard facts match placement identity;
- live-state capacity includes non-consumed residual values;
- final output placement satisfies the runtime ABI;
- evidence digest includes source, hardware, adapter, placement catalog,
  recipe catalog, and scheduler policy identities.

## 9. Failure Interpretation

The experiment fails closed when:

- a cut cannot publish complete custody;
- a requested placement cannot be represented by XPU boundary state;
- a collective schedules but cannot publish consumer-visible completion;
- a required recipe/mapping is absent from the declared catalog;
- runtime environment cannot load and schedule the pinned PT2/XPU pair.

Such failures are capability results, not reasons to synthesize zero-cost
conversion or guessed placement.

## 10. Delivery Sequence

1. Parse schema-v2 request without importing Torch.
2. Create the compatible Python/Torch/XPU experiment environment.
3. Implement `XpuOptimizationSession` with lazy Torch imports.
4. Verify E0 semantic facts and whole-program scheduling.
5. Implement automatic cut discovery and diagnostics.
6. Project the `mul` two-segment problem.
7. Run E3 exact placement DP.
8. Run E4 search-space measurements.

## 11. Results to Date

### Pinned Kimi Dense-FFN intake

```text
PT2 load: pass
XPU semantic import: pass
operations: 5
parameters: 3
result values: 1
automatic recommended cut: mul
typed partition: 2 stages, 1 handoff
```

The static batch-32 windowed whole-program profile ran longer than three
minutes and was stopped; it remains the E4 pressure fixture.

### Tiny isomorphic Dense-FFN

The reproducible Torch integration test generates a `32 -> 64 -> 32` PT2 with
the same five-operation branch/join structure.

```text
whole-program core0:       983 ns
whole-program batch-shard: 459 ns
whole-program query-shard: 459 ns
best whole-program catalog: 459 ns

automatic cut: mul
segment 0: 314 ns
segment 1: 167 ns
segmented placement DP: 481 ns
kernel-cut placement DP: 695 ns
```

The DP selects a 16-way resident RSRAM `mul` boundary and returns the final
output to DRAM. It explores 12 transitions, rejects 2, merges 4, and retains at
most 3 labels.

The segmented result is 22 ns slower than the best whole-program plan. This is
an expected and useful negative result: automatic segmentation must compare
against the whole-program baseline and may decide that no cut is beneficial.

The session now performs this comparison directly. The selected result is:

```text
kind: whole_program
plan: batch-shard
latency: 459 ns
```

The five-kernel baseline keeps every intermediate in the validated 16-way
RSRAM shard where possible:

```text
Dense gate: 261 ns
SiLU:         3 ns
Dense up:   261 ns
Mul:           3 ns
Dense down: 167 ns
total:       695 ns
```

It expands 57 transitions, rejects 16, merges 20, and retains at most 9 labels.
This establishes the correctness baseline for explicit transition placement;
the higher cost quantifies the scheduling and boundary cost of cutting every
kernel.

### Tiny linear chain

```text
Dense 32->64 -> SiLU -> Dense 64->32

whole core0:       784 ns
whole batch/query: 409 ns
SiLU two-segment:  431 ns
three-kernel DP:   431 ns
```

This is the primary fixture for composite input-collective experiments because
there is no branch concurrency to confound transition-cost attribution.

Mapping coverage for each linear kernel is currently:

```text
mapping modes: core0, all_cores_batch, all_cores_query
contracts: 12
mapping-induced activation placements: 3
mapping-induced parameter placements: 1
mapping-induced outputs: 3
```

Making all mapping alternatives explicit preserves the latency results but
raises the three-test Torch integration runtime to roughly 570 seconds. This
is recorded as an E4 search-cost failure: exact candidate coverage is correct,
but mapping preparation and scheduling need caching/pruning before scaling.
