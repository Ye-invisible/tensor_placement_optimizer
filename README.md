# Tensor Placement Optimizer

Backend-neutral dynamic programming for cross-kernel tensor placement. The
optimizer enumerates placements for every live tensor, asks a cost-model
backend for the best constrained execution of each kernel, and merges equal
boundary states by cumulative latency.

The backend-neutral cost-model contract, XPU plugin design, search-space
construction rules, and delivery milestones are specified in
[`docs/two_level_search_design.md`](docs/two_level_search_design.md).
The tensor-axis placement space and explicit placement-conversion DP extension
are specified in
[`docs/tensor_axis_placement_dp.md`](docs/tensor_axis_placement_dp.md).
The XPU-independent kernel-domain DP reference design is documented in
[`docs/domain_dp_design_zh.md`](docs/domain_dp_design_zh.md).
The proposed PT2 plus automatic-segmentation production input is specified in
[`docs/pt2_segment_placement_design.md`](docs/pt2_segment_placement_design.md).
The staged PT2 validation experiment is specified in
[`docs/pt2_intake_experiment.md`](docs/pt2_intake_experiment.md).
The kernel-by-kernel placement baseline is specified in
[`docs/kernel_cut_placement_design.md`](docs/kernel_cut_placement_design.md).
The focused PyTorch block suite and measurement matrix are documented in
[`docs/pytorch_block_experiments_zh.md`](docs/pytorch_block_experiments_zh.md).
The exact integration contract for the current unmodified XPU is documented in
[`docs/current_xpu_integration.md`](docs/current_xpu_integration.md).
The physical-DP adapter implemented against the current XPU is documented in
[`docs/xpu_physical_adapter_zh.md`](docs/xpu_physical_adapter_zh.md).
The reproducible PT2 physical-DP experiments are documented in
[`docs/physical_pt2_experiments_zh.md`](docs/physical_pt2_experiments_zh.md).
The pinned, read-only XPU integration boundary is specified in
[`docs/xpu_integration_boundary.md`](docs/xpu_integration_boundary.md).
The physical-placement, compute-placement, and delivery search order is
specified in
[`docs/physical_compute_search_order.md`](docs/physical_compute_search_order.md).
A schema-v2 request for the pinned Dense-FFN PT2 fixture is available at
[`examples/xpu_dense_ffn_request.yaml`](examples/xpu_dense_ffn_request.yaml).

## Ownership Boundary

- The optimizer owns cross-kernel placement enumeration, liveness, DP state
  merging, pruning, and global decisions.
- A placement search space owns domain-axis to physical-axis bindings and
  reverse input-placement candidates. It is independent from the cost model.
- A cost model owns device-specific feasibility and the best kernel time under
  fixed input and requested output placements.
- XPU is one cost model. The pinned XPU 2.6.6 source is in
  `third_party/xpu-simulator` at commit `2a6d3a74` (2026-11-19 18:41:43 +08:00).

## Input

The current schema-v1 examples use a handwritten graph for framework and
adapter tests. The planned production schema-v2 input references a saved
`torch.export` PT2 program and concrete input shapes; the XPU frontend will
reuse XPU's existing importer and privately retain the resulting semantic and
source facts. See
[`docs/tensor_axis_placement_dp.md`](docs/tensor_axis_placement_dp.md).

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
    kind: tensor
    attributes:
      memory: {tier: dram, owner: global}
      sharding:
        rank_placement: [null, null]
        core_placement: [null, null]
        partial_state: null
      local_format: {kind: row_major, parameters: {}}

required_output_placements:
  hidden:
    backend: xpu
    kind: tensor
    attributes:
      memory: {tier: dram, owner: global}
      sharding:
        rank_placement: [null, null]
        core_placement: [null, null]
        partial_state: null
      local_format: {kind: row_major, parameters: {}}
```

`operation` and kernel `attributes` are passed to the backend. A production
XPU input will identify an existing PT2/source operation or provide enough
semantic information for the adapter to construct a `SemanticProgram`.

## Development

```bash
git submodule update --init
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m tensor_placement_optimizer.cli examples/two_kernel.yaml
PYTHONPATH=src python -m tensor_placement_optimizer.cli \
  examples/axis_allgather_reuse.yaml --backend axis-analytical
PYTHONPATH=src python -m tensor_placement_optimizer.cli \
  examples/xpu_dense.yaml --backend xpu
PYTHONPATH=src python -m tensor_placement_optimizer.cli \
  examples/xpu_dense_gelu_dense.yaml --backend xpu
```

The analytical backend is a deterministic framework test. `XpuCostModel`
currently supports validated A4E BF16 rank-two Dense and unary GELU, SiLU, and
ReLU paths with canonical DRAM, core0 RSRAM, and 16-way core-sharded RSRAM
placements. For a DRAM-only boundary it compares the
declared core0, batch-sharded, and query-sharded XPU mapping families. Core0
RSRAM admits the core0 family and 16-way RSRAM admits the two sharded families.
Standalone transitions use `schedule_imported_semantic_card`; distributed
handoffs use XPU's preparation, custody reconciliation, and prepared scheduling
owners. The backend returns the lower real XPU latency. Unsupported operations,
hardware, or placements fail closed.

Distributed RSRAM transitions carry an opaque producer artifact beside the
placement. The core DP never inspects that artifact; the XPU backend uses it to
reconcile actual producer custody with the next kernel's physical readers.
Live RSRAM capacity is checked jointly across the complete DP state against
the pinned hardware snapshot.

The backend-neutral DP also supports explicit input placement preparation.
[`examples/axis_allgather_reuse.yaml`](examples/axis_allgather_reuse.yaml)
demonstrates a row-sharded tensor gathered once before its first consumer and
reused by a second consumer: `30 + 20 + 20 = 70 ns`, rather than two sharded
kernel paths costing `80 + 80 = 160 ns`.

The XPU configuration uses `XpuAxisPlacementSearchSpace` for joint placement
transitions. A transition derives required inputs and produced outputs from one
physical-axis binding assignment. Multiple physical axes may bind the same
tensor linear axis; their ordered coordinates use an explicit linearization.
`XpuCostModel` receives fixed input/output placements,
translates them to every compatible XPU mapping family, and returns the lowest
scheduled cost. XPU recipes do not define the outer DP search space.

## XPU Adapter Contract

For each DP transition the adapter:

1. Resolve `KernelSpec` to an XPU `SemanticProgram`.
2. Convert live input placements to XPU `BoundaryTensorState` values.
3. Convert requested output placements to output destinations/constraints.
4. Translate the fixed axis placements to compatible XPU mapping plans.
5. Evaluate those plans with XPU and select the minimum cost.
6. Return latency, exact output placements, metrics, diagnostics, and an input
   evidence digest.

The DP never imports XPU compiler or scheduler types.
