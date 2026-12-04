from __future__ import annotations

import argparse
import json
from pathlib import Path

from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.model import thaw
from tensor_placement_optimizer.physical_dp import optimize_physical_placements
from tensor_placement_optimizer.request import parse_optimization_request


class FilteredDomains:
    def __init__(self, source, allowed_storage_domains):
        self.source = source
        self.allowed = frozenset(allowed_storage_domains)

    def placements_for(self, tensor):
        return tuple(
            placement for placement in self.source.placements_for(tensor)
            if thaw(placement.attributes)["storage_domain"] in self.allowed
        )

    def placement_fact(self, tensor, placement):
        return self.source.placement_fact(tensor, placement)

    def capacity_by_domain(self):
        return self.source.capacity_by_domain()

    def usage_by_domain(self, tensors, placements):
        return self.source.usage_by_domain(tensors, placements)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run PT2 kernel-cut physical placement DP with XPU costs"
    )
    parser.add_argument("source")
    parser.add_argument("--xpu-root", default="third_party/xpu-simulator")
    parser.add_argument("--hardware", default="A4E")
    parser.add_argument(
        "--placement-set",
        choices=("full", "dram-only", "core0", "distributed"),
        default="full",
    )
    parser.add_argument("--output")
    parser.add_argument("--beam-width", type=int)
    parser.add_argument(
        "--segmentation",
        choices=("auto", "whole", "per-operation", "isolated"),
        default="auto",
    )
    parser.add_argument(
        "--isolate-operation", action="append", dest="isolated_operations",
        help="Isolate this imported operation ID; group adjacent remaining operations. Repeat for multiple IDs.",
    )
    args = parser.parse_args(argv)
    if args.beam_width is not None and args.beam_width <= 0:
        parser.error("--beam-width must be a positive integer")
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
    })
    session = XpuOptimizationSession.from_request(
        request, source_root=Path(args.xpu_root).resolve()
    )
    if segmentation == "auto":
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
    allowed = {
        "full": ("global-dram", "core0-rsram", "all-core-rsram"),
        "dram-only": ("global-dram",),
        "core0": ("global-dram", "core0-rsram"),
        "distributed": ("global-dram", "all-core-rsram"),
    }[args.placement_set]
    domains = FilteredDomains(all_domains, allowed)
    # The cost adapter must enumerate the same output domain seen by the DP.
    cost_model = cost_model.for_placement_domains(domains)
    common = {
        "schema_version": 1,
        "source": str(source),
        "hardware": args.hardware,
        "placement_set": args.placement_set,
        "search_mode": "beam" if args.beam_width else "exact",
        "beam_width": args.beam_width,
        "segmentation": segmentation,
        "recommended_cuts": list(session.recommended_cuts),
        "isolated_operations": args.isolated_operations,
        "kernels": [
            {"id": kernel.id, "inputs": list(kernel.inputs), "outputs": list(kernel.outputs)}
            for kernel in problem.kernels
        ],
        "kernel_count": len(problem.kernels),
        "cost_cache_size": 0,
        "layers": [],
        "tensor_domain_sizes": {
            tensor.id: len(domains.placements_for(tensor))
            for tensor in problem.tensors
        },
    }
    try:
        result = optimize_physical_placements(
            problem,
            domains,
            cost_model,
            max_labels_per_stage=args.beam_width,
            layer_statistics=common["layers"],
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
    payload = {
        **common,
        "status": "ok",
        "backend_stats": getattr(cost_model, "statistics", {}),
        "total_latency_ns": result.total_latency_ns,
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
