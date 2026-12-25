"""Run with PYTHONPATH=src:scripts .venv-pt2/bin/python scripts/cross_shard_probe.py 18|3|qb."""
import sys,json
from pathlib import Path
from dataclasses import replace
import torch
from run_launch7 import ArchlabOptimizationSession, parse_optimization_request
from layer0_boundaries import separate_launches
from tensor_placement_optimizer.model import thaw

case=sys.argv[1]
root=Path('artifacts/auto345')/(case+'_128_1')
path=Path('artifacts/heads_one512/layer0.pt2') if case=='18' else next(root.glob('*.pt2'))
cfg=dict(schema_version=2,source=str(path.resolve()),hardware='A4E',output_policy='retain')
if case!='18':
    ep=torch.export.load(path)
    cfg['advanced']=dict(input_shapes={str(k):list(x.shape) for k,x in zip(ep.graph_signature.user_inputs,ep.example_inputs[0])})
session=ArchlabOptimizationSession.from_request(parse_optimization_request(cfg),
    source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
if case=='18':
    names,(p,d,m)=separate_launches(session)
else:
    from archlab.application.card_stage_chain import ImportedCardStage
    from archlab.application.card_stage_partition import partition_imported_card_stage
    prog=session.source.program
    groups=tuple(map(tuple,json.loads((root/'result.json').read_text())['operation_groups']))
    names=['+'.join(g) for g in groups]
    part=partition_imported_card_stage(ImportedCardStage(prog,prog.external_tensor_ids),handoff_memory='dram',operation_groups=groups)
    p,d,m=session._build_physical_partition(part,'segment')
if p.kernels:
    last=m._segments[-1]
    m._segments=(*m._segments[:-1],replace(last,root_values=tuple(v for v in last.root_values if v.tensor_id in p.kernels[-1].inputs),result_values=p.kernels[-1].outputs))
m=m.for_placement_domains(d)
t=p.tensors_by_id
def label(v):
    a=thaw(v.attributes)
    if a['owner']!='all_cores':return a['owner']
    axes=list(a['local_shape'])
    return ''.join(str(axes.index(a['axis_bindings'][i])) if i in a['axis_bindings'] else '-' for i in ('row','col'))
with open(f'docs/final/shards_{case}.jsonl','w') as out:
    for name,k in zip(names,p.kernels):
        opts={x:{label(v):v for v in m.supported_placements_for(t[x],d.placements_for(t[x]))} for x in k.inputs}
        for mode in ('core0','--','00','0-','01','11'):
            req={}
            for x,o in opts.items():
                code=mode
                if mode!='core0' and x.startswith(('b_lifted','c_lifted','p_w','p_gamma')):
                    code=mode.replace('0','-').replace('1','0')
                if mode!='core0' and (name in ('qa','kv','kpe','output') or (case!='18' and name.endswith('/contract'))):
                    code=mode.replace('1','-') if x==k.inputs[0] else mode.replace('0','-').replace('1','1' if case=='3' else '0')
                req[x]=o.get(code,o.get('--',o.get('core0')))
            inputs={x:label(v) for x,v in req.items()}
            res=list(m.evaluate_fixed_inputs(k,t,req,{},req))
            row=dict(name=name,mode=mode,inputs=inputs,results=[dict(ok=r.feasible,ns=r.latency_ns,diag=r.diagnostics,outputs={x:label(v) for x,v in r.output_placements}) for r in res])
            print(json.dumps(row),file=out,flush=True)
