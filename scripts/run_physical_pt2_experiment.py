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
    args = parser.parse_args(argv)

    source = Path(args.source).resolve()
    request = parse_optimization_request({
        "schema_version": 2,
        "source": str(source),
        "hardware": args.hardware,
    })
    session = XpuOptimizationSession.from_request(
        request, source_root=Path(args.xpu_root).resolve()
    )
    problem, all_domains, cost_model = (
        session.build_physical_kernel_cut_problem()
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
    result = optimize_physical_placements(problem, domains, cost_model)
    payload = {
        "schema_version": 1,
        "source": str(source),
        "hardware": args.hardware,
        "placement_set": args.placement_set,
        "kernel_count": len(problem.kernels),
        "tensor_domain_sizes": {
            tensor.id: len(domains.placements_for(tensor))
            for tensor in problem.tensors
        },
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
        Path(args.output).write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
