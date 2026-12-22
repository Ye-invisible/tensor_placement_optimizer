"""Probe XPU transition estimates for all-core placement pairs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.model import thaw
from tensor_placement_optimizer.request import parse_optimization_request


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--tensor", default="p_up_weight")
    parser.add_argument("--hardware", default="A4E")
    parser.add_argument("--xpu-root", type=Path, default=Path("third_party/xpu-simulator"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    source = args.source.resolve()
    session = XpuOptimizationSession.from_request(
        parse_optimization_request({
            "schema_version": 2,
            "source": str(source),
            "hardware": args.hardware,
        }),
        source_root=args.xpu_root.resolve(),
    )
    problem, domains, provider = session.build_physical_segment_problem()
    kernel = problem.kernels[0]
    tensors = problem.tensors_by_id
    if args.tensor not in kernel.inputs:
        parser.error(f"--tensor must name an input of {kernel.id}: {kernel.inputs}")

    initial = dict(problem.initial_placements)
    requested_base = {name: initial[name] for name in kernel.inputs}
    all_core = tuple(
        placement
        for placement in domains.placements_for(tensors[args.tensor])
        if thaw(placement.attributes)["storage_domain"] == "all-core-rsram"
    )
    rows = []
    summary = Counter()
    for source_placement in all_core:
        inventory = {**initial, args.tensor: source_placement}
        for target_placement in all_core:
            requested = {**requested_base, args.tensor: target_placement}
            estimate = provider.estimate_transition(
                kernel, tensors, inventory, {}, requested
            )
            summary[(estimate.status, estimate.reason)] += 1
            rows.append({
                "source": source_placement.to_dict(),
                "target": target_placement.to_dict(),
                "status": estimate.status,
                "lower_bound_ns": estimate.lower_bound_ns,
                "reason": estimate.reason,
            })
    report = {
        "source": str(source),
        "hardware": args.hardware,
        "xpu_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.xpu_root, text=True
        ).strip(),
        "kernel": kernel.id,
        "tensor": args.tensor,
        "source_inventory_kind": "synthetic external inventory at source placement",
        "placement_count": len(all_core),
        "pair_count": len(rows),
        "summary": [
            {"status": status, "reason": reason, "count": count}
            for (status, reason), count in sorted(summary.items())
        ],
        "pairs": rows,
    }
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
