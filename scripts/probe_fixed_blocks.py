"""Probe independent fixed blocks using preplaced inputs and natural outputs."""
import json
import sys
from pathlib import Path
import yaml
from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.partition_search import block_boundaries
from tensor_placement_optimizer.request import parse_optimization_request


def pick(t, domain, mode):
    axes = [a for a, _ in t.shape]
    for p in domain.placements_for(t):
        a = p.to_dict()["attributes"]
        if a["storage_domain"] == mode:
            return p
        if a["storage_domain"] != "all-core-rsram":
            continue
        if mode == "grid" and len(axes) >= 2 and a["axis_bindings"] == dict(row=axes[-2], col=axes[-1]):
            return p
        if mode == "replica" and a["mesh_placement"] == "replicated":
            return p
        if mode == "line" and axes and a["mesh_as_line_axis"] == axes[-1]:
            return p


def probe(path):
    req = parse_optimization_request(yaml.safe_load(path.read_text()), base_dir=path.resolve().parent)
    s = XpuOptimizationSession.from_request(req, source_root=Path("third_party/xpu-simulator"))
    cuts = block_boundaries(s)
    problem, domains, provider = s.build_physical_segment_problem(cuts)
    for i, (k, stage) in enumerate(zip(problem.kernels, s.partition(cuts).stages, strict=True)):
        for mode in ("grid", "replica", "line", "core0-rsram", "global-dram"):
            inputs = {n: pick(problem.tensors_by_id[n], domains, mode) for n in k.inputs}
            row = dict(block=i+1, ops=[op.id for op in stage.program.operations], mode=mode)
            if None in inputs.values():
                row["status"] = "unavailable"
            else:
                row["inputs"] = {n:p.to_dict() for n,p in inputs.items()}
                try:
                    results = provider.evaluate_fixed_inputs(k, problem.tensors_by_id, inputs, {}, inputs)
                    row["results"] = [dict(ok=r.feasible, ns=r.latency_ns, reason=r.diagnostics,
                                           outputs={n:p.to_dict() for n,p in r.output_placements}) for r in results]
                    row["status"] = "ok" if any(r["ok"] for r in row["results"]) else "rejected"
                except Exception as exc:
                    row.update(status="error", error=repr(exc))
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
