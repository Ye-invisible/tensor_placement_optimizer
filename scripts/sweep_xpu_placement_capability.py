"""Enumerate fixed input placements for every XPU kernel-cut in a PT2 graph.

The sweep deliberately evaluates every structurally valid placement tuple.  A
kernel is treated as a standalone boundary: all of its inputs are declared as
external inventory at the selected placement, so no result depends on a
synthetic predecessor custody.  This measures the public placed-block
contract's expressiveness, not an end-to-end DP path.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import signal
import subprocess
from time import perf_counter

from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.model import thaw
from tensor_placement_optimizer.request import parse_optimization_request


def _placement_summary(placement):
    attrs = thaw(placement.attributes)
    return {
        key: attrs[key]
        for key in (
            "storage_domain", "memory", "owner", "mesh_placement",
            "axis_bindings", "replication_axes", "mesh_as_line_axis",
        )
    }


def _status(results):
    feasible = [result for result in results if result.feasible]
    if feasible:
        winner = min(feasible, key=lambda result: result.latency_ns)
        return "supported", winner, ()
    diagnostics = tuple(dict.fromkeys(
        message for result in results for message in result.diagnostics
    ))
    if any("cannot encode" in message or "requires" in message
           or "not supported" in message for message in diagnostics):
        return "unsupported_contract", None, diagnostics
    return "infeasible", None, diagnostics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--xpu-root", type=Path, default=Path("third_party/xpu-simulator"))
    parser.add_argument("--archlab-root", type=Path)
    parser.add_argument("--hardware", default="A4E")
    parser.add_argument("--kernel", action="append", help="Kernel id to sweep; repeatable")
    parser.add_argument("--host-timeout-seconds", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.host_timeout_seconds <= 0:
        parser.error("--host-timeout-seconds must be positive")

    def timeout(_signum, _frame):
        raise TimeoutError("XPU placement capability sweep exceeded host budget")

    request = parse_optimization_request({
        "schema_version": 2,
        "source": str(args.source.resolve()),
        "hardware": args.hardware,
        "output_policy": "retain",
    })
    backend = "archlab" if args.archlab_root else "xpu"
    source_root = (args.archlab_root or args.xpu_root).resolve()
    session_class = ArchlabOptimizationSession if args.archlab_root else XpuOptimizationSession
    session = session_class.from_request(
        request, source_root=source_root
    )
    problem, domains, provider = session.build_physical_kernel_cut_problem()
    tensors = problem.tensors_by_id
    selected = tuple(kernel for kernel in problem.kernels
                     if not args.kernel or kernel.id in set(args.kernel))
    unknown = set(args.kernel or ()) - {kernel.id for kernel in selected}
    if unknown:
        parser.error(f"unknown kernel ids: {sorted(unknown)}")

    report = {
        "schema_version": 1,
        "kind": "xpu-fixed-input-placement-capability-sweep",
        "source": str(args.source.resolve()),
        "hardware": args.hardware,
        "backend": backend,
        "xpu_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=source_root, text=True
        ).strip() if (source_root / ".git").exists() else "release-source",
        "boundary_semantics": "each kernel input is independent external inventory",
        "kernels": [],
    }
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(args.host_timeout_seconds)
    try:
        for kernel in selected:
            choices = [domains.placements_for(tensors[name]) for name in kernel.inputs]
            records, counts = [], Counter()
            started = perf_counter()
            for values in product(*choices):
                requested = dict(zip(kernel.inputs, values, strict=True))
                try:
                    results = provider.evaluate_fixed_inputs(
                        kernel, tensors, requested, {}, requested,
                    )
                    status, winner, diagnostics = _status(results)
                except Exception as exc:  # Preserve unexpected backend evidence.
                    status, winner = "error", None
                    diagnostics = (f"{type(exc).__name__}: {exc}",)
                counts[status] += 1
                row = {
                    "inputs": {name: _placement_summary(value)
                               for name, value in requested.items()},
                    "status": status,
                }
                if winner is not None:
                    row.update(
                        latency_ns=winner.latency_ns,
                        outputs={name: _placement_summary(value)
                                 for name, value in winner.output_placements},
                        evidence_digest=winner.evidence_digest,
                    )
                else:
                    row["diagnostics"] = list(diagnostics)
                records.append(row)
            report["kernels"].append({
                "id": kernel.id,
                "inputs": list(kernel.inputs),
                "outputs": list(kernel.outputs),
                "placement_counts": {
                    name: len(values) for name, values in zip(kernel.inputs, choices, strict=True)
                },
                "combination_count": len(records),
                "summary": dict(counts),
                "elapsed_seconds": perf_counter() - started,
                "results": records,
            })
    finally:
        signal.alarm(0)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
