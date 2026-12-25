import sys,json,time
from pathlib import Path
from itertools import product
from tensor_placement_optimizer.model import thaw
from tensor_placement_optimizer.physical_dp import optimize_physical_placements
from run_launch7 import ArchlabOptimizationSession,parse_optimization_request,replace
from layer0_boundaries import separate_launches
case=sys.argv[1]
dest=Path('artifacts/supplement')/(case+'_baseline.json')
if case=='18':
    path=Path('artifacts/heads_one512/layer0.pt2')
    session=ArchlabOptimizationSession.from_request(parse_optimization_request(dict(schema_version=2,source=str(path.resolve()),hardware='A4E',output_policy='retain')),source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
    names,(p,d,m)=separate_launches(session)
else:
    import torch
    root=Path('artifacts/auto345')/sys.argv[1]
    base=json.loads((root/'result.json').read_text())
    path=next(root.glob('*.pt2'))
    ep=torch.export.load(path)
    args=ep.example_inputs[0]
    session = ArchlabOptimizationSession.from_request(parse_optimization_request(dict(
        schema_version=2,advanced=dict(input_shapes={str(k):list(x.shape) for k,x in zip(ep.graph_signature.user_inputs,args)}), source=str(path.resolve()), hardware='A4E', output_policy='retain')),
        source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
    from archlab.application.card_stage_chain import ImportedCardStage
    from archlab.application.card_stage_partition import partition_imported_card_stage
    prog=session.source.program
    groups=tuple(map(tuple,base['operation_groups']))
    part=partition_imported_card_stage(ImportedCardStage(prog,prog.external_tensor_ids),handoff_memory='dram',operation_groups=groups)
    p,d,m=session._build_physical_partition(part,'segment')
    last=m._segments[-1]
    m._segments=(*m._segments[:-1],replace(last,root_values=tuple(v for v in last.root_values if v.tensor_id in p.kernels[-1].inputs),result_values=p.kernels[-1].outputs))
m=m.for_placement_domains(d)
t=p.tensors_by_id
def run(policy):
    inv,art,steps={},{},[]
    start=time.monotonic()
    for i,k in enumerate(p.kernels):
        opts=[m.supported_placements_for(t[x],d.placements_for(t[x])) for x in k.inputs]
        best=None
        for vs in product(*opts):
            if policy!='greedy' and any(thaw(v.attributes).get('owner')!=policy for v in vs):continue
            req=dict(zip(k.inputs,vs))
            for r in m.evaluate_fixed_inputs(k,t,req|inv,art,req):
                if r.feasible and (best is None or r.latency_ns<best[0].latency_ns):
                    best=r,req
        if not best:
            return dict(failed_at=i,steps=steps)
        r,req=best
        for x,v in req.items():inv.setdefault(x,v)
        expected=(dict(r.retained_input_placements) or req)|dict(r.output_placements)
        steps.append(dict(inputs=req,outputs=dict(r.output_placements),ns=r.latency_ns))
        changed={x for x,v in expected.items() if x in inv and inv[x]!=v}
        inv.update(expected)
        future={x for z in p.kernels[i+1:] for x in z.inputs}|set(p.graph_outputs)
        inv={x:v for x,v in inv.items() if x in future}
        art=m.update_artifacts(tensors=t,live_placements=inv,previous_artifacts=art,result_artifacts=dict(r.retained_artifacts),changed_placements=changed)
    return dict(ns=sum(s['ns'] for s in steps),seconds=time.monotonic()-start,steps=steps)
results={}
for policy in ('core0','all_cores','greedy'):
    results[policy]=run(policy)
    dest.write_text(json.dumps(results,default=lambda x:x.to_dict(),indent=2))
