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

Set `initial_input_policy: preplaced` in the request, or pass
`--initial-input-policy preplaced`, to let the optimizer choose the placement
of each external input or weight when it first enters a segmented block,
without charging its preparation. Inputs used only by later segments neither
occupy earlier live-state capacity nor multiply earlier search states.
Subsequent conversions, internal operand delivery, communication, and output
requirements still apply. Results include the selected `initial_placements`.
The default `dram` policy introduces each input at its first use in the
request's declared placement.

Set `output_policy: retain` or pass `--output-policy retain` to let final
outputs remain in the placement selected by the optimizer, including distributed
RSRAM. The default `gather` requires complete final outputs in global DRAM.
`retain` removes that final destination constraint; actual output writes and
communication required by the selected implementation remain charged. Inspect
the reported output placements before passing the result to a consumer.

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
  --no-mapping-baseline-pruning
```

`--transition-preselection` obtains a cheap conversion lower bound before a
full placed-block evaluation. `--mapping-baseline-pruning` compares it with
identity mapping costs for the same input placement group. This heuristic is off by default and can discard a globally optimal path.
`--transition-alpha` controls the fraction of that conversion lower bound
assumed to remain on the critical path for this comparison: `1.0` is the
default no-overlap assumption; values such as `0.8` or `0.6` retain more
candidates to account for possible conversion/compute overlap.

Exact CLI runs first build a feasible beam-4 incumbent, then use its latency
as the exact-search upper bound. The two passes share a process-local backend
query cache keyed by complete placement and custody state, so queries reached
by both passes do not reschedule XPU. Use `--incumbent-beam-width 0` to disable
this step, or `--beam-width N` for an explicitly approximate beam-only run.

Before Cartesian input enumeration, the backend removes placements that its
public contract cannot encode. Before an expensive placed-block schedule, it
also checks the backend's conservative source-plus-destination memory lower
bound. The result statistics report these separately as
`domain_pruned_placements` and `memory_preflight_pruned_queries`.

Both execution entry points default to **per-operation** segmentation: every
imported PT2 operation is a placement-search boundary. Pass
`--segmentation auto` to `run_physical_pt2_experiment.py`, or
`--no-kernel-cuts` to the CLI, to use the importer's recommended grouped cuts.

Compare two exact configurations and one heuristic on the real two-segment fixture:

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

### Optional XPU partition search

Use `--partition-search simplify` to build indivisible blocks from accepted
operation boundaries. A single-use map or contraction feeding the next map
can join it unless the value is returned or the cut is forced. XPU controls
internal placements. This heuristic can exclude useful cuts.

Use `--partition-search joint --partition-limit 16` to search only between
blocks. Start with all block boundaries and then only mandatory cuts.
Expand the lowest-latency unexpanded trial by toggling each optional divider
until the budget is spent or all combinations have been evaluated.
Inspect `block_boundaries` for the possible divider positions.
Only importer-accepted
cuts are used. Both modes honor forced and forbidden cuts. Each partition runs
a separate placement search. The result minimizes latency among successful
trials. Beam search may miss feasible paths. Inspect `partition_trials` and
`selected_cuts` in JSON. Statistics cover the winning partition only.
