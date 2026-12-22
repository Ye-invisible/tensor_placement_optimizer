"""Compare exact and heuristic physical searches on one real PT2 placement case."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import subprocess
from time import perf_counter

from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.physical_domain import (
    FilteredPhysicalPlacementDomainProvider,
)
from tensor_placement_optimizer.physical_dp import optimize_physical_placements
from tensor_placement_optimizer.request import parse_optimization_request


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--xpu-root", type=Path, default=Path("third_party/xpu-simulator"))
    parser.add_argument("--hardware", default="A4E")
    parser.add_argument(
        "--placement-set",
        choices=("full", "dram-only", "core0", "distributed"),
        default="core0",
    )
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")

    source = args.source.resolve()
    session = XpuOptimizationSession.from_request(
        parse_optimization_request({
            "schema_version": 2,
            "source": str(source),
            "hardware": args.hardware,
        }),
        source_root=args.xpu_root.resolve(),
    )
    report = {
        "source": str(source),
        "hardware": args.hardware,
        "xpu_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.xpu_root, text=True
        ).strip(),
        "segmentation": "automatic",
        "placement_set": args.placement_set,
        "recommended_cuts": list(session.recommended_cuts),
        "runs": [],
    }
    reference = None
    signal.signal(signal.SIGALRM, _raise_timeout)
    try:
        for name, transition_preselection, mapping_baseline_pruning in (
            ("unpruned_exact", False, False),
            ("trans_exact", True, False),
            ("trans_and_baseline_heuristic", True, True),
        ):
            problem, all_domains, cost_model = session.build_physical_segment_problem()
            allowed = {
                "full": ("global-dram", "core0-rsram", "all-core-rsram"),
                "dram-only": ("global-dram",),
                "core0": ("global-dram", "core0-rsram"),
                "distributed": ("global-dram", "all-core-rsram"),
            }[args.placement_set]
            domains = FilteredPhysicalPlacementDomainProvider(all_domains, allowed)
            cost_model = cost_model.for_placement_domains(domains)
            layers = []
            started = perf_counter()
            signal.alarm(args.timeout_seconds)
            try:
                result = optimize_physical_placements(
                    problem,
                    domains,
                    cost_model,
                    transition_preselection=transition_preselection,
                    mapping_baseline_pruning=mapping_baseline_pruning,
                    layer_statistics=layers,
                )
            finally:
                signal.alarm(0)
            row = {
                "name": name,
                "elapsed_seconds": perf_counter() - started,
                "total_latency_ns": result.total_latency_ns,
                "final_placements": {
                    tensor_id: placement.to_dict()
                    for tensor_id, placement in result.final_placements
                },
                "stats": result.stats.__dict__,
                "layers": layers,
                "backend_stats": cost_model.statistics,
            }
            if reference is None:
                reference = row
            elif not mapping_baseline_pruning and result.total_latency_ns != reference["total_latency_ns"]:
                raise AssertionError(
                    f"{name} changed exact result from "
                    f"{reference['total_latency_ns']} to {result.total_latency_ns}"
                )
            report["runs"].append(row)
    finally:
        signal.alarm(0)

    encoded = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


def _raise_timeout(_signum, _frame):
    raise TimeoutError("transition pruning case exceeded host time budget")


if __name__ == "__main__":
    main()
