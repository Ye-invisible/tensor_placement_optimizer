# Tensor Placement Optimizer

Backend-neutral dynamic programming for cross-kernel tensor placement. The
optimizer enumerates placements for every live tensor, asks a cost-model
backend for the best constrained execution of each kernel, and merges equal
boundary states by cumulative latency.

## Ownership Boundary

- The optimizer owns cross-kernel placement enumeration, liveness, DP state
  merging, pruning, and global decisions.
- A cost model owns placement vocabulary, device-specific feasibility, and the
  best kernel time under fixed input and requested output placements.
- XPU is one cost model. The pinned XPU 2.6.6 source is in
  `third_party/xpu-simulator` at commit `2a6d3a74` (2026-11-19 18:41:43 +08:00).

## Input

The public YAML deliberately contains no XPU axes or internal recipe classes:

```yaml
schema_version: 1
tensors:
  - id: x
    shape: {M: 128, K: 4096}
    dtype: bf16
    role: input
kernels:
  - id: projection
    operation: matmul
    inputs: [x]
    outputs: [hidden]
graph_inputs: [x]
graph_outputs: [hidden]
initial_placements:
  x:
    backend: xpu
    kind: distributed_tensor
    attributes: {memory: dram, execution_group: core0}
```

`operation` and kernel `attributes` are passed to the backend. A production
XPU input will identify an existing PT2/source operation or provide enough
semantic information for the adapter to construct a `SemanticProgram`.

## Development

```bash
git submodule update --init
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m tensor_placement_optimizer.cli examples/two_kernel.yaml
```

The analytical backend is only a framework test. `XpuCostModel` intentionally
remains non-operational until one real kernel has been lowered through
`schedule_imported_semantic_card`; it will not report synthetic numbers as XPU
evidence.

## XPU Adapter Contract

For each DP transition the adapter will:

1. Resolve `KernelSpec` to an XPU `SemanticProgram`.
2. Convert live input placements to XPU `BoundaryTensorState` values.
3. Convert requested output placements to output destinations/constraints.
4. Let XPU select the best compatible implementation and schedule it.
5. Return latency, exact output placements, metrics, diagnostics, and an input
   evidence digest.

The DP never imports XPU compiler or scheduler types.
