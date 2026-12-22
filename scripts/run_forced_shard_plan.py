"""Measure one explicit all-core full-shard plan without placement search."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.fixed_baseline import (
    FixedPlacementStep,
    execute_fixed_placement_plan,
)
from tensor_placement_optimizer.model import thaw
from tensor_placement_optimizer.request import parse_optimization_request


def _placement(domains, tensor, storage_domain, bindings=None):
    for placement in domains.placements_for(tensor):
        attributes = thaw(placement.attributes)
        if attributes["storage_domain"] != storage_domain:
            continue
        if bindings is None or attributes["axis_bindings"] == bindings:
            return placement
    raise ValueError(
        f"{tensor.id}: no {storage_domain} placement with bindings {bindings}"
    )


def _full_shard(domains, tensor):
    axes = [axis for axis, _ in tensor.shape]
    if len(axes) != 2:
        raise ValueError(f"{tensor.id}: forced full-shard runner requires rank two")
    return _placement(
        domains, tensor, "all-core-rsram", {"row": axes[0], "col": axes[1]}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--xpu-root", type=Path, default=Path("third_party/xpu-simulator"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = args.source.resolve()
    session = XpuOptimizationSession.from_request(
        parse_optimization_request({
            "schema_version": 2,
            "source": str(source),
            "hardware": "A4E",
            "output_policy": "retain",
        }),
        source_root=args.xpu_root.resolve(),
    )
    problem, domains, provider = session.build_physical_kernel_cut_problem()
    provider = provider.for_placement_domains(domains)
    tensors = problem.tensors_by_id
    shard = {name: _full_shard(domains, tensor) for name, tensor in tensors.items()}
    # This is a steady-state contract: graph inputs are already placed and
    # graph outputs remain distributed.  It deliberately excludes DRAM entry
    # and exit transfers from a shard-path measurement.
    problem = replace(
        problem,
        initial_placements=tuple((name, shard[name]) for name in problem.graph_inputs),
        required_output_placements=(),
    )
    plan = tuple(
        FixedPlacementStep(
            kernel.id,
            tuple((name, shard[name]) for name in kernel.inputs),
            tuple(
                (name, shard[name]) for name in kernel.outputs
            ),
        )
        for kernel in problem.kernels
    )
    payload = {
        "source": str(source),
        "plan_kind": "forced_all_core_full_shard",
        "initial_input_policy": "preplaced",
        "output_policy": "retain",
        "status": "failed",
        "steps": [],
    }
    try:
        result = execute_fixed_placement_plan(problem, provider, plan)
        payload.update(
            status="ok",
            total_latency_ns=result.total_latency_ns,
            steps=[
                {
                    "kernel_id": step.kernel_id,
                    "latency_ns": step.latency_ns,
                    "source_placements": {name: value.to_dict() for name, value in step.source_placements},
                    "requested_input_placements": {name: value.to_dict() for name, value in step.requested_input_placements},
                    "output_placements": {name: value.to_dict() for name, value in step.output_placements},
                    "evidence_digest": step.evidence_digest,
                }
                for step in result.steps
            ],
        )
    except Exception as error:
        payload["error"] = f"{type(error).__name__}: {error}"
    payload["backend_stats"] = provider.statistics
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if payload["status"] != "ok":
        raise SystemExit(payload["error"])


if __name__ == "__main__":
    main()
