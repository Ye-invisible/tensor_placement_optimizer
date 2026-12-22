"""PYTHONPATH=src:examples OMP_NUM_THREADS=1 .venv-pt2/bin/python scripts/xpu_controls.py"""
from pathlib import Path
from dataclasses import replace
import json
import torch
import export_real_blocks_pt2 as e
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.request import parse_optimization_request
from tensor_placement_optimizer.model import thaw

class Operation(torch.nn.Module):
    def forward(self,x,w):
        if op=='rows':
            return x.mean(1,keepdim=True)
        if op=='cols':
            return x.mean(0,keepdim=True)
        return x+w

def probe(op,inputs):
    ref=Operation()(*inputs)
    case=replace(e.CASES[0],name=op,factory=Operation,inputs=lambda:inputs,
                 input_axes={'x':('m','n'),'w':('m','n')},
                 outputs=(('y',tuple(ref.shape)),),logical_kernels=(op,))
    path=e.export_case(case,out)
    assert torch.equal(torch.export.load(path).module()(*inputs),ref)
    req=parse_optimization_request(dict(schema_version=2,source=str(path.resolve()),hardware='A4E',output_policy='retain'))
    p,d,m=ArchlabOptimizationSession.from_request(req,source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2').build_physical_segment_problem(cuts=())
    k,=p.kernels
    t=p.tensors_by_id
    def pick(n,c):
        axes=[a for a,_ in t[n].shape]
        for v in m.supported_placements_for(t[n],d.placements_for(t[n])):
            a=thaw(v.attributes)
            if c=='C' and a['owner']=='core0':return v
            if c!='C' and a['owner']=='all_cores' and a['axis_bindings']==dict(zip(('row','col'),[] if c=='R' else [axes[int(i)] for i in c])):return v
        raise ValueError((n,c))
    choices=['C','R','00','11','01','10']
    for a in choices:
        for b in (choices[1:] if op=='dense' and a!='C' else ['R' if op=='bias' and a!='C' else a]):
            sel={n:pick(n,a if n=='x' else b) for n in k.inputs}
            results=m.evaluate_fixed_inputs(k,t,sel,{},sel)
            best=min((r for r in results if r.feasible),key=lambda v:v.latency_ns,default=None)
            row=dict(op=op,placements={n:thaw(v.attributes) for n,v in sel.items()},a=a,b=b if 'w' in sel else None)
            if best:
                metrics=thaw(best.metrics)['xpu_metrics']
                row.update(ns=best.latency_ns,complete=metrics['compute_timing_complete'])
            else:row.update(reason=[msg for r in results for msg in r.diagnostics])
            rows.append(row)

out=Path('artifacts/controls')
out.mkdir(exist_ok=True)
rows=[]
torch.manual_seed(42)
x=torch.randn(512,128,dtype=torch.bfloat16)
bias=torch.randn(1,128,dtype=torch.bfloat16)
full=bias.expand_as(x).contiguous()
assert torch.equal(x+bias,x+full)
for op in ('dense','bias','rows','cols'):
    try:
        probe(op,(x,bias if op=='bias' else full))
    except Exception as exc:
        if op!='cols' or 'unsupported last-axis mean contract' not in str(exc):raise
        rows.append(dict(op=op,import_error=str(exc)))
    (out/'controls.json').write_text(json.dumps(rows,indent=2))
