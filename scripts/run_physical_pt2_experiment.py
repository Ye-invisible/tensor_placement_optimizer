from __future__ import annotations

import argparse
import json
import subprocess
import signal
from pathlib import Path

from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.physical_domain import (
    FilteredPhysicalPlacementDomainProvider,
)
from tensor_placement_optimizer.baseline_cli import add_baseline_options, resolve_baseline
from tensor_placement_optimizer.physical_dp import (
    optimize_physical_placements,
    optimize_with_beam_incumbent,
)
from tensor_placement_optimizer.model import thaw
from tensor_placement_optimizer.request import parse_optimization_request


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run PT2 kernel-cut physical placement DP with XPU costs"
    )
    parser.add_argument("source")
    parser.add_argument("--xpu-root", default="third_party/xpu-simulator")
    parser.add_argument("--archlab-root", type=Path)
    parser.add_argument("--hardware", default="A4E")
    parser.add_argument(
        "--placement-set",
        choices=("full", "dram-only", "core0", "distributed"),
        default="full",
    )
    parser.add_argument("--output")
    parser.add_argument("--beam-width", type=int)
    add_baseline_options(parser)
    parser.add_argument(
        "--upper-bound-ns", type=int,
        help=("Known feasible end-to-end upper bound for exact bound pruning; "
              "does not enable beam search."),
    )
    parser.add_argument("--output-policy", choices=("gather", "retain"), default="gather")
    parser.add_argument("--initial-input-policy", choices=("dram", "preplaced"), default="dram")
    parser.add_argument("--transition-preselection", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--transition-alpha", type=float, default=1.0)
    parser.add_argument(
        "--mapping-baseline-pruning",
        action=argparse.BooleanOptionalAction, default=False,
        help=("Heuristic, may discard the optimum. Use identity mapping costs with transition lower bounds to "
              "prefilter Cartesian input candidates."),
    )
    parser.add_argument("--host-timeout-seconds", type=int, default=120)
    parser.add_argument(
        "--segmentation",
        choices=("launch-auto", "launch-all", "auto-edges", "layer0-groups", "layer0-auto", "auto", "whole", "per-operation", "isolated"),
        default="per-operation",
        help=("Default: isolate every imported input operation. Use auto to "
              "apply the importer's recommended cut policy."),
    )
    parser.add_argument(
        "--isolate-operation", action="append", dest="isolated_operations",
        help="Isolate this imported operation ID; group adjacent remaining operations. Repeat for multiple IDs.",
    )
    args = parser.parse_args(argv)
    if args.beam_width is not None and args.beam_width <= 0:
        parser.error("--beam-width must be a positive integer")
    baseline, baseline_width = resolve_baseline(parser, args)
    if args.upper_bound_ns is not None and args.upper_bound_ns < 0:
        parser.error("--upper-bound-ns must be nonnegative")
    if args.host_timeout_seconds <= 0:
        parser.error("--host-timeout-seconds must be positive")
    if args.mapping_baseline_pruning and not args.transition_preselection:
        parser.error(
            "--mapping-baseline-pruning requires --transition-preselection"
        )
    if not 0.0 <= args.transition_alpha <= 1.0:
        parser.error("--transition-alpha must be in [0, 1]")
    segmentation = args.segmentation
    if args.isolated_operations is not None:
        if segmentation not in {"auto", "isolated"}:
            parser.error(
                "--isolate-operation cannot be combined with this segmentation mode"
            )
        segmentation = "isolated"
    if segmentation == "isolated" and not args.isolated_operations:
        parser.error(
            "isolated segmentation requires at least one --isolate-operation"
        )

    source = Path(args.source).resolve()
    request = parse_optimization_request({
        "schema_version": 2,
        "source": str(source),
        "hardware": args.hardware,
        "output_policy": args.output_policy,
    })
    backend = "archlab" if args.archlab_root else "xpu"
    source_root = (args.archlab_root or Path(args.xpu_root)).resolve()
    session_class = ArchlabOptimizationSession if args.archlab_root else XpuOptimizationSession
    session = session_class.from_request(request, source_root=source_root)
    launch_sizes = None
    if segmentation in ("launch-auto", "launch-all"):
        # Audited PT2 exports only. Never split the three MLA result views.
        layouts = {
            "mla_q_kv_a_projection.pt2": ((), (4,)),
            "tilelang_projection_norm_projection.pt2": (("matmul", "to_8"), (1, 16, 1)),
        }
        if source.name not in layouts or backend != "archlab":
            parser.error("No audited ArchLab launch map for this input")
        boundaries, launch_sizes = layouts[source.name]
        problem, all_domains, cost_model = session.build_physical_segment_problem(cuts=boundaries)
        if tuple(len(s.operations) for s in cost_model._segments) != launch_sizes:
            raise ValueError("Launch map differs from imported PT2")
    elif segmentation in ("layer0-auto", "layer0-groups"):
        from layer0_boundaries import GROUPS, select
        selected = select(session, source)
        if segmentation == "layer0-groups":
            from layer0_boundaries import partition_groups
            selected, (problem, all_domains, cost_model) = partition_groups(session)
        else:
            problem, all_domains, cost_model = session.build_physical_segment_problem(cuts=selected)
    elif segmentation == "auto":
        problem, all_domains, cost_model = (
            session.build_physical_segment_problem()
        )
    elif segmentation == "whole":
        problem, all_domains, cost_model = (
            session.build_physical_segment_problem(cuts=())
        )
    else:
        problem, all_domains, cost_model = (
            session.build_physical_kernel_cut_problem(
                isolated_operations=(
                    frozenset(args.isolated_operations)
                    if args.isolated_operations is not None
                    else None
                )
            )
        )
    if (source.name == "tilelang_projection_norm_projection.pt2"
            and segmentation in ("launch-auto", "launch-all", "auto-edges", "per-operation") and backend == "archlab"):
        # Keep the residual in DP inventory but out of the final matmul ABI.
        from dataclasses import replace
        *prefix, last = cost_model._segments
        op, = last.operations
        if set(last.result_values) - set(op.outputs) == {"to_2"}:
            cost_model._segments = (*prefix, replace(last, result_values=op.outputs,
                root_values=tuple(v for v in last.root_values if v.tensor_id in op.inputs)))
    kernel_groups = None
    if segmentation in ("auto-edges", "launch-auto"):
        cuts = set(session.recommended_cuts)
        groups = []
        group = 0
        for kernel in problem.kernels:
            groups.append(group)
            boundary = cuts.intersection(kernel.outputs)
            if boundary:
                group += 1
                cuts -= boundary
        if cuts:
            raise ValueError(f"Unmatched kernel boundaries: {cuts}")
        kernel_groups = tuple(groups)
    allowed = {
        "full": ("global-dram", "core0-rsram", "all-core-rsram"),
        "dram-only": ("global-dram",),
        "core0": ("global-dram", "core0-rsram"),
        "distributed": ("global-dram", "all-core-rsram"),
    }[args.placement_set]
    domains = FilteredPhysicalPlacementDomainProvider(all_domains, allowed)
    # The cost adapter must enumerate the same output domain seen by the DP.
    cost_model = cost_model.for_placement_domains(domains)
    common = {
        "schema_version": 1,
        "source": str(source),
        "backend": backend,
        "hardware": args.hardware,
        "output_policy": args.output_policy,
        "placement_set": args.placement_set,
        "initial_input_policy": args.initial_input_policy,
        "search_mode": "beam" if args.beam_width else ("heuristic" if args.mapping_baseline_pruning else "exact"),
        "beam_width": args.beam_width,
        "baseline": baseline,
        "incumbent_beam_width": baseline_width,
        "upper_bound_ns": args.upper_bound_ns,
        "segmentation": segmentation,
        "launch_sizes": launch_sizes,
        "kernel_groups": kernel_groups,
        **({"launch_groups": GROUPS, "selected_cuts": selected}
           if segmentation.startswith("layer0-") else {}),
        "recommended_cuts": list(session.recommended_cuts),
        "isolated_operations": args.isolated_operations,
        "kernels": [
            {"id": kernel.id, "inputs": list(kernel.inputs), "outputs": list(kernel.outputs)}
            for kernel in problem.kernels
        ],
        "kernel_count": len(problem.kernels),
        "xpu_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=source_root, text=True
        ).strip() if (source_root / ".git").exists() else "release-source",
        "transition_preselection": args.transition_preselection,
        "mapping_baseline_pruning": args.mapping_baseline_pruning,
        "transition_alpha": args.transition_alpha,
        "max_compute_candidates": None,
        "cost_cache_size": 0,
        "layers": [],
        "tensor_domain_sizes": {
            tensor.id: len(domains.placements_for(tensor))
            for tensor in problem.tensors
        },
    }
    try:
        def timeout_handler(signum, frame):
            raise TimeoutError("physical search exceeded host time budget")
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(args.host_timeout_seconds)
        common_search = {
            "kernel_groups": kernel_groups,
            "upper_bound_ns": args.upper_bound_ns,
            "layer_statistics": common["layers"],
            "transition_preselection": args.transition_preselection,
            "mapping_baseline_pruning": args.mapping_baseline_pruning,
            "transition_alpha": args.transition_alpha,
            "initial_input_policy": args.initial_input_policy,
        }
        incumbent = None
        if baseline is not None:
            incumbent = optimize_with_beam_incumbent(
                problem, domains, cost_model,
                baseline_beam_width="combined" if baseline == "combined" else baseline_width,
                **common_search,
            )
            result = incumbent.result
            common["baseline_costs_ns"] = incumbent.baseline_costs
            common["incumbent_latency_ns"] = incumbent.baseline.total_latency_ns if incumbent.baseline else None
            common["incumbent_cache_entries"] = incumbent.cache_entries
        else:
            result = optimize_physical_placements(
                problem, domains, cost_model,
                max_labels_per_stage=args.beam_width,
                **common_search,
            )
    except Exception as exc:
        payload = {
            **common,
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "backend_stats": getattr(cost_model, "statistics", {}),
        }
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
        raise
    finally:
        signal.alarm(0)
    payload = {
        **common,
        "status": "ok",
        "backend_stats": getattr(cost_model, "statistics", {}),
        "total_latency_ns": result.total_latency_ns,
        "initial_placements": {
            name: placement.to_dict() for name, placement in result.initial_placements
        },
        "stats": result.stats.__dict__,
        "decisions": [
            {
                "kernel_id": decision.kernel_id,
                "latency_ns": decision.latency_ns,
                "inputs": {
                    name: placement.to_dict()
                    for name, placement in decision.source_input_placements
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
        "diagnostics": list(result.diagnostics),
    }
    encoded = json.dumps(payload, indent=2) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
