from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import yaml

from .backends.xpu import XpuOptimizationSession
from .backends.archlab import ArchlabOptimizationSession
from .model import thaw
from .physical_domain import FilteredPhysicalPlacementDomainProvider
from tensor_placement_optimizer.baseline_cli import add_baseline_options, resolve_baseline
from .physical_dp import optimize_physical_placements, optimize_with_beam_incumbent
from .partition_search import block_boundaries, best_partition
from .request import parse_optimization_request


def main(argv: list[str] | None = None, *, launch_segments=None) -> int:
    parser = argparse.ArgumentParser(
        description="Optimize PT2 tensor placements with XPU placed-block costs"
    )
    parser.add_argument("request")
    parser.add_argument("--output")
    parser.add_argument("--xpu-root", default="third_party/xpu-simulator")
    parser.add_argument(
        "--archlab-root",
        help=("ArchLab 2.7.2 release source root. When provided, use the "
              "ArchLab placed-block adapter instead of the legacy XPU adapter."),
    )
    parser.add_argument(
        "--kernel-cuts", action=argparse.BooleanOptionalAction, default=True,
        help=("Split at every imported input kernel (default). Pass "
              "--no-kernel-cuts for importer-recommended automatic grouping."),
    )
    parser.add_argument(
        "--placement-set",
        choices=("full", "dram-only", "core0", "distributed"),
        default="full",
    )
    parser.add_argument("--beam-width", type=int)
    parser.add_argument("--semantic-inheritance", action="store_true",
                        help="Keep separate stages and inherit one same-shape input on map/cast stages (ArchLab).")
    add_baseline_options(parser)
    parser.add_argument("--output-policy", choices=("gather", "retain"))
    parser.add_argument("--initial-input-policy", choices=("dram", "preplaced"))
    parser.add_argument("--transition-preselection", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mapping-baseline-pruning", action=argparse.BooleanOptionalAction, default=False,
                        help="Opt into heuristic pruning that may discard the optimum.")
    parser.add_argument(
        "--transition-alpha", type=float,
        help=("Fraction of the transition lower bound assumed to remain on the "
              "critical path for mapping-baseline pruning (0 through 1)."),
    )
    parser.add_argument("--partition-search", choices=("simplify", "joint", "contraction"))
    parser.add_argument("--partition-limit", type=int, default=16)
    args = parser.parse_args(argv)
    if args.beam_width is not None and args.beam_width <= 0:
        parser.error("--beam-width must be a positive integer")
    if args.semantic_inheritance and not args.archlab_root:
        parser.error("--semantic-inheritance requires --archlab-root")
    baseline, baseline_width = resolve_baseline(parser, args)
    if args.mapping_baseline_pruning and not args.transition_preselection:
        parser.error(
            "--mapping-baseline-pruning requires --transition-preselection"
        )
    if args.transition_alpha is not None and not 0.0 <= args.transition_alpha <= 1.0:
        parser.error("--transition-alpha must be in [0, 1]")

    request_path = Path(args.request)
    request = parse_optimization_request(
        yaml.safe_load(request_path.read_text(encoding="utf-8")),
        base_dir=request_path.resolve().parent,
    )
    if args.output_policy is not None:
        request = replace(request, output_policy=args.output_policy)
    session_class = ArchlabOptimizationSession if args.archlab_root else XpuOptimizationSession
    session = session_class.from_request(
        request, source_root=Path(args.archlab_root or args.xpu_root)
    )
    if args.partition_search == "contraction":
        if not args.archlab_root or not args.kernel_cuts:
            parser.error("contraction requires --archlab-root and --kernel-cuts")
        if request.overrides.force_cuts:
            parser.error("contraction does not support forced cuts")
    elif args.partition_search and (args.archlab_root or not args.kernel_cuts):
        parser.error("--partition-search requires XPU and conflicts with --no-kernel-cuts")
    if args.partition_limit < 1:
        parser.error("--partition-limit must be positive")
    allowed = {
        "full": ("global-dram", "core0-rsram", "all-core-rsram"),
        "dram-only": ("global-dram",),
        "core0": ("global-dram", "core0-rsram"),
        "distributed": ("global-dram", "all-core-rsram"),
    }[args.placement_set]
    common_search = {
        "transition_preselection": args.transition_preselection,
        "mapping_baseline_pruning": args.mapping_baseline_pruning,
        "transition_alpha": (args.transition_alpha if args.transition_alpha is not None
                             else request.search.transition_alpha),
        "initial_input_policy": args.initial_input_policy or request.initial_input_policy,
    }

    def solve(cuts):
        if args.partition_search == "contraction":
            problem, domains, cost_model = session.build_group_problem(cuts)
        elif cuts is not None:
            problem, domains, cost_model = session.build_physical_segment_problem(cuts)
        elif args.kernel_cuts:
            problem, domains, cost_model = session.build_physical_kernel_cut_problem()
        else:
            problem, domains, cost_model = session.build_physical_segment_problem()
        domains = FilteredPhysicalPlacementDomainProvider(domains, allowed)
        cost_model = cost_model.for_placement_domains(domains)
        search = common_search.copy()
        if args.semantic_inheritance:
            search["semantic_kinds"] = cost_model.inheritance_kinds(problem.kernels)
        incumbent = None
        if baseline is not None:
            incumbent = optimize_with_beam_incumbent(
                problem, domains, cost_model,
                baseline_beam_width="combined" if baseline == "combined" else baseline_width,
                **search,
            )
            result = incumbent.result
        else:
            result = optimize_physical_placements(
                problem, domains, cost_model,
                max_labels_per_stage=args.beam_width,
                **search,
            )
        return result, incumbent, cost_model

    search_info = {}
    if args.partition_search == "contraction":
        from archlab.ir.semantic import SemanticKind
        from .partition_search import best_contraction_partition

        segments = (launch_segments(session) if launch_segments else
                    tuple(stage.program for stage in session.kernel_partition().stages))
        result, incumbent, cost_model, search_info = best_contraction_partition(
            segments, SemanticKind.CONTRACTION, solve,
            limit=args.partition_limit, forbidden=request.overrides.forbid_cuts,
        )
    elif args.partition_search:
        boundaries = block_boundaries(session)
        result, incumbent, cost_model, cuts, trials = best_partition(
            boundaries, solve, forced=request.overrides.force_cuts,
            limit=1 if args.partition_search == "simplify" else args.partition_limit,
        )
        search_info = {"block_boundaries": boundaries, "selected_cuts": cuts,
                       "partition_trials": trials}
    else:
        result, incumbent, cost_model = solve(None)
    payload = {
        "source": str(request.workload.path),
        "search_mode": "beam" if args.beam_width else ("heuristic" if args.mapping_baseline_pruning else "exact"),
        "beam_width": args.beam_width,
        "mapping_baseline_pruning": args.mapping_baseline_pruning,
        "transition_preselection": args.transition_preselection,
        "backend": "archlab" if args.archlab_root else "xpu",
        "hardware": thaw(request.hardware_reference),
        **search_info,
        "segmentation": args.partition_search or ("kernel" if args.kernel_cuts else "automatic"),
        "placement_set": args.placement_set,
        "baseline": baseline,
        "incumbent_beam_width": baseline_width,
        "incumbent_latency_ns": (
            incumbent.baseline.total_latency_ns if incumbent and incumbent.baseline else None
        ),
        "baseline_costs_ns": incumbent.baseline_costs if incumbent else {},
        "incumbent_cache_entries": (
            incumbent.cache_entries if incumbent is not None else None
        ),
        "output_policy": request.output_policy,
        "initial_input_policy": args.initial_input_policy or request.initial_input_policy,
        "initial_placements": {
            name: placement.to_dict() for name, placement in result.initial_placements
        },
        "intake": session.summary(),
        "total_latency_ns": result.total_latency_ns,
        "final_placements": {
            tensor_id: placement.to_dict()
            for tensor_id, placement in result.final_placements
        },
        "decisions": [
            {
                "kernel": decision.kernel_id,
                "latency_ns": decision.latency_ns,
                "source_inputs": {
                    name: placement.to_dict()
                    for name, placement in decision.source_input_placements
                },
                "selected_inputs": {
                    name: placement.to_dict()
                    for name, placement in decision.selected_input_placements
                },
                "retained_inputs": {
                    name: placement.to_dict()
                    for name, placement in decision.retained_input_placements
                },
                "outputs": {
                    name: placement.to_dict()
                    for name, placement in decision.output_placements
                },
                "metrics": thaw(decision.metrics),
                "evidence_digest": decision.evidence_digest,
            }
            for decision in result.decisions
        ],
        "stats": asdict(result.stats),
        "transition_alpha": (args.transition_alpha if args.transition_alpha is not None
                             else request.search.transition_alpha),
        "diagnostics": list(result.diagnostics),
        "backend_stats": cost_model.statistics,
    }
    encoded = json.dumps(payload, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
