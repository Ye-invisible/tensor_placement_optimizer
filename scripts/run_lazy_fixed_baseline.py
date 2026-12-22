"""Build a replayed end-to-end upper bound under lazy graph-input arrival."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.model import thaw
from tensor_placement_optimizer.request import parse_optimization_request


def _placement(domains, tensor, storage_domain):
    return next(
        placement for placement in domains.placements_for(tensor)
        if thaw(placement.attributes)["storage_domain"] == storage_domain
    )


def _run_policy(problem, domains, provider, storage_domain):
    """Replay a fixed storage policy, introducing roots at their first use."""
    tensors = problem.tensors_by_id
    roots = frozenset(problem.graph_inputs)
    inventory = {}
    artifacts = {}
    total = 0
    steps = []
    for index, kernel in enumerate(problem.kernels):
        arriving = [name for name in kernel.inputs if name not in inventory]
        if not set(arriving) <= roots:
            raise ValueError(f"{kernel.id}: input is neither live nor a graph root")
        for name in arriving:
            inventory[name] = _placement(domains, tensors[name], storage_domain)
        requested = {
            name: _placement(domains, tensors[name], storage_domain)
            for name in kernel.inputs
        }
        results = provider.evaluate_fixed_inputs(
            kernel, tensors, inventory, artifacts, requested
        )
        feasible = tuple(result for result in results if result.feasible)
        if not feasible:
            diagnostics = tuple(
                message for result in results for message in result.diagnostics
            )
            detail = "; ".join(dict.fromkeys(diagnostics)) or "no feasible result"
            raise ValueError(f"{kernel.id}: {detail}")
        selected = min(feasible, key=lambda result: result.latency_ns)
        retained = dict(selected.retained_input_placements) or requested
        outputs = dict(selected.output_placements)
        changed = {
            name for name, placement in {**retained, **outputs}.items()
            if name in inventory and inventory[name] != placement
        }
        inventory.update(retained)
        inventory.update(outputs)
        artifacts = provider.update_artifacts(
            tensors=tensors,
            live_placements=inventory,
            previous_artifacts=artifacts,
            result_artifacts=dict(selected.retained_artifacts),
            changed_placements=changed,
        )
        future = {
            name for later in problem.kernels[index + 1:] for name in later.inputs
        } | set(problem.graph_outputs)
        inventory = {name: value for name, value in inventory.items() if name in future}
        artifacts = {name: value for name, value in artifacts.items() if name in inventory}
        total += selected.latency_ns
        steps.append({
            "kernel_id": kernel.id,
            "latency_ns": selected.latency_ns,
            "arriving_inputs": arriving,
            "requested_inputs": {name: value.to_dict() for name, value in requested.items()},
            "outputs": {name: value.to_dict() for name, value in outputs.items()},
            "evidence_digest": selected.evidence_digest,
        })
    return {"status": "ok", "total_latency_ns": total, "steps": steps}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--xpu-root", type=Path, default=Path("third_party/xpu-simulator"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    source = args.source.resolve()
    session = XpuOptimizationSession.from_request(
        parse_optimization_request({
            "schema_version": 2, "source": str(source), "hardware": "A4E",
            "output_policy": "retain",
        }), source_root=args.xpu_root.resolve(),
    )
    problem, domains, provider = session.build_physical_kernel_cut_problem()
    provider = provider.for_placement_domains(domains)
    payload = {
        "source": str(source), "segmentation": "per-operation",
        "initial_input_policy": "preplaced-lazy-entry",
        "output_policy": "retain", "policies": {}, "selected_upper_bound_ns": None,
    }
    for name, storage in (("dram", "global-dram"), ("core0", "core0-rsram")):
        try:
            payload["policies"][name] = _run_policy(problem, domains, provider, storage)
        except Exception as error:
            payload["policies"][name] = {
                "status": "failed", "error": f"{type(error).__name__}: {error}",
            }
    feasible = [
        row["total_latency_ns"] for row in payload["policies"].values()
        if row["status"] == "ok"
    ]
    if feasible:
        payload["selected_upper_bound_ns"] = min(feasible)
    payload["backend_stats"] = provider.statistics
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "source": source.name, "upper_bound_ns": payload["selected_upper_bound_ns"],
        "policies": {name: row["status"] for name, row in payload["policies"].items()},
    }))
    return 0 if feasible else 1


if __name__ == "__main__":
    raise SystemExit(main())
