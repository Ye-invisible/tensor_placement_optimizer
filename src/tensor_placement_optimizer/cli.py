from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import yaml

from .backends.xpu import XpuOptimizationSession
from .model import thaw
from .physical_domain import FilteredPhysicalPlacementDomainProvider
from .physical_dp import optimize_physical_placements
from .request import parse_optimization_request


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Optimize PT2 tensor placements with XPU placed-block costs"
    )
    parser.add_argument("request")
    parser.add_argument("--output")
    parser.add_argument("--xpu-root", default="third_party/xpu-simulator")
    parser.add_argument("--kernel-cuts", action="store_true")
    parser.add_argument(
        "--placement-set",
        choices=("full", "dram-only", "core0", "distributed"),
        default="full",
    )
    parser.add_argument("--beam-width", type=int)
    parser.add_argument("--transition-preselection", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mapping-baseline-pruning", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.beam_width is not None and args.beam_width <= 0:
        parser.error("--beam-width must be a positive integer")
    if args.mapping_baseline_pruning and not args.transition_preselection:
        parser.error(
            "--mapping-baseline-pruning requires --transition-preselection"
        )

    request_path = Path(args.request)
    request = parse_optimization_request(
        yaml.safe_load(request_path.read_text(encoding="utf-8")),
        base_dir=request_path.resolve().parent,
    )
    session = XpuOptimizationSession.from_request(
        request, source_root=Path(args.xpu_root)
    )
    if args.kernel_cuts:
        problem, domains, cost_model = session.build_physical_kernel_cut_problem()
    else:
        problem, domains, cost_model = session.build_physical_segment_problem()
    allowed = {
        "full": ("global-dram", "core0-rsram", "all-core-rsram"),
        "dram-only": ("global-dram",),
        "core0": ("global-dram", "core0-rsram"),
        "distributed": ("global-dram", "all-core-rsram"),
    }[args.placement_set]
    domains = FilteredPhysicalPlacementDomainProvider(domains, allowed)
    cost_model = cost_model.for_placement_domains(domains)
    result = optimize_physical_placements(
        problem,
        domains,
        cost_model,
        max_labels_per_stage=args.beam_width,
        transition_preselection=args.transition_preselection,
        mapping_baseline_pruning=args.mapping_baseline_pruning,
    )
    payload = {
        "source": str(request.workload.path),
        "hardware": thaw(request.hardware_reference),
        "segmentation": "kernel" if args.kernel_cuts else "automatic",
        "placement_set": args.placement_set,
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
