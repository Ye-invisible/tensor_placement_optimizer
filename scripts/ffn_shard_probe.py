"""Probe fixed FFN requests without DP or input transfers."""
import json
from pathlib import Path
from dataclasses import replace
import torch
from run_launch7 import ArchlabOptimizationSession, parse_optimization_request
from tensor_placement_optimizer.model import thaw

root = Path("artifacts/auto345/4_128_1")
path = next(root.glob("*.pt2"))
args = torch.export.load(path).example_inputs[0]
ep = torch.export.load(path)
session = ArchlabOptimizationSession.from_request(parse_optimization_request(dict(
    schema_version=2, hardware="A4E", output_policy="retain", source=str(path.resolve()),
    advanced=dict(input_shapes={str(k): list(x.shape) for k, x in zip(ep.graph_signature.user_inputs, args)}))),
    source_root=Path.home()/"archlab-2.7.2-source/xpu-simulator-v2.7.2")
from archlab.application.card_stage_chain import ImportedCardStage
from archlab.application.card_stage_partition import partition_imported_card_stage

def layout(v):
    a = thaw(v.attributes)
    if a["owner"] != "all_cores":
        return a["owner"]
    axes = list(a["local_shape"])
    return "".join(str(axes.index(a["axis_bindings"][key])) if key in a["axis_bindings"] else "-"
                   for key in ("row", "col"))

def probe(groups, split, out):
    prog = session.source.program
    part = partition_imported_card_stage(ImportedCardStage(prog, prog.external_tensor_ids),
        handoff_memory="dram", operation_groups=tuple(map(tuple, groups)))
    p, d, m = session._build_physical_partition(part, "segment")
    last = m._segments[-1]
    m._segments = (*m._segments[:-1], replace(last, root_values=tuple(
        v for v in last.root_values if v.tensor_id in p.kernels[-1].inputs), result_values=p.kernels[-1].outputs))
    m = m.for_placement_domains(d)
    t = p.tensors_by_id
    for i, k in enumerate(p.kernels):
        if split and not 1 <= i <= 7:
            continue
        op = "+".join(groups[i])
        opts = {x: {layout(v): v for v in m.supported_placements_for(t[x], d.placements_for(t[x]))}
                for x in k.inputs}
        for mode in ("core0","00","01","11","--","0-","-1"):
            req = {}
            for x, choices in opts.items():
                code = mode
                if mode != "core0":
                    if x.startswith("b_lifted") and "contract" in op:
                        code = mode.replace("0","-").replace("1","0")
                    elif x.startswith("b_lifted"):
                        code = mode.replace("0","-").replace("1","0")
                    elif "contract" in op:
                        code = mode.replace("1","-")
                    elif x in ("rsqrt","mean","add_1"):
                        code = mode.replace("1","-")
                req[x] = choices[code]
            results = list(m.evaluate_fixed_inputs(k,t,req,{},req))
            row = dict(op=op, mode=mode, inputs={x:layout(v) for x,v in req.items()},
                       results=[dict(ns=r.latency_ns if r.feasible else None,
                        outputs={x:layout(v) for x,v in r.output_placements}, diagnostics=r.diagnostics)
                        for r in results])
            print(json.dumps(row),file=out,flush=True)
groups = json.loads((root/"result.json").read_text())["operation_groups"]
with Path("docs/final/ffn_shards.jsonl").open("w") as out:
    probe(groups[:1]+[[x] for x in groups[1]]+groups[2:], True, out)
    probe(groups, False, out)
