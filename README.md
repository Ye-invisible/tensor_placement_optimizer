# Tensor Placement Optimizer

PT2 physical tensor-placement optimization backed by XPU placed-block cost
queries. The optimizer tracks each live tensor's physical placement and opaque
XPU custody across segment boundaries, then uses dynamic programming to select
the lowest-latency feasible path.

```text
saved torch.export PT2
  -> XPU semantic intake and stage partitioning
  -> physical placement domain
  -> layered placement DP
  -> XPU placed-block delivery, mapping, and scheduling
  -> selected placements and custody-aware execution path
```

## Scope

The active execution path is:

```text
XpuOptimizationSession
  -> build_physical_segment_problem or build_physical_kernel_cut_problem
  -> optimize_physical_placements
  -> XpuPlacedBlockProvider
```

The pinned XPU source is `teams/milestone@caba33d3f287`. The adapter uses the
public placed-block API and never imports XPU compiler or scheduler types into
the DP core.

The current reference physical domain is a 4x4 card with global DRAM, core0
RSRAM, and all-core RSRAM. XPU remains responsible for kernel-local delivery,
compute mapping, communication, and scheduling.

## Input

Use a schema-v2 request:

```yaml
schema_version: 2
source: artifacts/decoder_layer.pt2
hardware: A4E
```

`advanced` accepts concrete input shapes, runtime boundary inventory, required
output placements, beam width, and cut overrides. PT2 is the authoritative
source for graph semantics.

## Run

```bash
PYTHONPATH=src .venv-pt2/bin/python -m unittest discover -s tests -v

PYTHONPATH=src .venv-pt2/bin/python -m tensor_placement_optimizer.cli \
  examples/xpu_dense_ffn_request.yaml \
  --xpu-root third_party/xpu-simulator \
  --placement-set full

PYTHONPATH=src .venv-pt2/bin/python scripts/run_physical_pt2_experiment.py \
  artifacts/tiny_dense_ffn.pt2 \
  --placement-set full \
  --transition-preselection \
  --mapping-baseline-pruning
```

`--transition-preselection` obtains a cheap conversion lower bound before a
full placed-block evaluation. `--mapping-baseline-pruning` compares it with
identity mapping costs for the same input placement group.

Compare all three exact search modes on the real two-segment fixture:

```bash
PYTHONPATH=src .venv-pt2/bin/python scripts/run_transition_pruning_case.py \
  artifacts/tiny_dense_ffn.pt2 \
  --placement-set full \
  --output /tmp/tiny_dense_ffn_transition_report.json
```

## Design Notes

- [PT2 segmentation and placement design](docs/pt2_segment_placement_design.md)
- [Placed-block provider contract](docs/xpu_placed_block_provider_zh.md)
- [Physical placement, compute placement, and delivery](docs/physical_compute_search_order.md)
- [Transition preselection](docs/transition_preselection.md)
- [Mimic validation](docs/mimic_placed_block_dp_validation_zh.md)

真实输入和可直接运行的请求见 [真实输入目录](examples/real_inputs/README.md)。CLI 和 physical experiment 默认开启 transition preselection、mapping baseline pruning，使用 full placement 和 exact 搜索。
