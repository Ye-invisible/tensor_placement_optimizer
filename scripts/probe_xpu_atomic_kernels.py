"""Probe every per-operation PT2 kernel through the public XPU placed-block API.

Each operation is treated as an independent external-boundary block: every
input is supplied as global DRAM inventory and outputs are left natural.  This
is an interface-capability probe, not a valid end-to-end execution path.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.model import thaw
from tensor_placement_optimizer.request import parse_optimization_request


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--xpu-root", type=Path, default=Path("third_party/xpu-simulator"))
    parser.add_argument("--archlab-root", type=Path)
    parser.add_argument("--hardware", default="A4E")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    request = parse_optimization_request({
        "schema_version": 2, "source": str(args.source.resolve()),
        "hardware": args.hardware, "output_policy": "retain",
    })
    backend = "archlab" if args.archlab_root else "xpu"
    source_root = (args.archlab_root or args.xpu_root).resolve()
    session_class = ArchlabOptimizationSession if args.archlab_root else XpuOptimizationSession
    session = session_class.from_request(request, source_root=source_root)
    problem, domains, provider = session.build_physical_kernel_cut_problem()
    tensors = problem.tensors_by_id

    def dram(name):
        return next(value for value in domains.placements_for(tensors[name])
                    if thaw(value.attributes)["storage_domain"] == "global-dram")

    rows = []
    for kernel in problem.kernels:
        requested = {name: dram(name) for name in kernel.inputs}
        try:
            results = provider.evaluate_fixed_inputs(kernel, tensors, requested, {}, requested)
            feasible = [result for result in results if result.feasible]
            diagnostics = list(dict.fromkeys(message for result in results for message in result.diagnostics))
            if feasible:
                winner = min(feasible, key=lambda result: result.latency_ns)
                rows.append({
                    "kernel": kernel.id, "inputs": list(kernel.inputs), "outputs": list(kernel.outputs),
                    "status": "supported", "latency_ns": winner.latency_ns,
                    "natural_outputs": {name: thaw(value.attributes) for name, value in winner.output_placements},
                    "evidence_digest": winner.evidence_digest,
                })
            else:
                rows.append({"kernel": kernel.id, "inputs": list(kernel.inputs), "outputs": list(kernel.outputs),
                             "status": "rejected", "diagnostics": diagnostics})
        except Exception as exc:
            rows.append({"kernel": kernel.id, "inputs": list(kernel.inputs), "outputs": list(kernel.outputs),
                         "status": "error", "diagnostics": [f"{type(exc).__name__}: {exc}"]})
    payload = {
        "schema_version": 1, "kind": "xpu-atomic-kernel-probe",
        "source": str(args.source.resolve()), "hardware": args.hardware,
        "backend": backend,
        "xpu_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source_root, text=True).strip() if (source_root / ".git").exists() else "release-source",
        "boundary_semantics": "independent external DRAM inputs; natural outputs",
        "summary": {"supported": sum(row["status"] == "supported" for row in rows),
                    "rejected": sum(row["status"] == "rejected" for row in rows),
                    "error": sum(row["status"] == "error" for row in rows)},
        "kernels": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
