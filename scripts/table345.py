import sys,json,torch,time
from pathlib import Path
from itertools import product
from math import inf
from dataclasses import replace
from run_launch7 import ArchlabOptimizationSession,parse_optimization_request
from tensor_placement_optimizer.branch_dp import eliminate
root=Path('artifacts/auto345')/sys.argv[1]
dest=Path('artifacts/table345')/(root.name+'.json')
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
start=time.monotonic()
t=p.tensors_by_id
domains,states,last,actions={},{},{},{}
factors=[]
stats=[]
def encode(row):
    return tuple(sorted(row.items()))
def domain(x):
    return m.supported_placements_for(t[x],d.placements_for(t[x]))
for i,k in enumerate(p.kernels):
    prior={x:last[x] for x in k.inputs if x in last}
    parents=tuple(dict.fromkeys(prior.values()))
    future={x for z in p.kernels[i+1:] for x in z.inputs}
    costs={}
    acts={}
    ids={}
    count=0
    identity={}
    stage_start=time.monotonic()
    for vs in product(*(domain(x) for x in k.inputs)):
        req=dict(zip(k.inputs,vs))
        count+=1
        ok=[r for r in m.evaluate_fixed_inputs(k,t,req,{},req) if r.feasible]
        if ok:
            identity[vs]=ok
    initial=count
    initial_s=time.monotonic()-stage_start
    print(i,'identity',count,len(identity),flush=True)
    cache={}
    for key in product(*(domains[j] for j in parents)):
        idx=dict(zip(parents,key))
        shared={x:states[j][idx[j]][x] for x,j in prior.items()}
        for vs,ok in identity.items():
            req=dict(zip(k.inputs,vs))
            src=req|shared
            results=ok
            if src!=req:
                ck=(encode(src),vs)
                if ck not in cache:
                    cache[ck]=[r for r in m.evaluate_fixed_inputs(k,t,src,{},req) if r.feasible]
                    count+=1
                results=cache[ck]
            for r in results:
                updates=(dict(r.retained_input_placements) or req)|dict(r.output_placements)
                state=encode({x:v for x,v in updates.items() if x in future})
                label=ids.setdefault(state,len(ids))
                cell=key+(label,)
                if r.latency_ns<costs.get(cell,inf):
                    costs[cell]=r.latency_ns
                    acts[cell]=(req,dict(r.output_placements),updates,r.latency_ns)
    assert ids,i
    states[i]=[dict(st) for st in ids]
    domains[i]=range(len(ids))
    scope=parents+(i,)
    factors.append((scope,lambda *key,c=costs:c.get(key,inf)))
    actions[i]=(scope,acts)
    last.update({x:i for x in (*k.inputs,*k.outputs)})
    stats.append(dict(queries=count,identity_queries=initial,identity_feasible=len(identity),identity_s=initial_s,seconds=time.monotonic()-stage_start,rows=len(costs),labels=len(ids)))
    print(i,stats[-1],flush=True)
built=time.monotonic()
solution=eliminate(domains,factors)
solved=time.monotonic()
inv={}
art={}
steps=[]
for i,k in enumerate(p.kernels):
    scope,acts=actions[i]
    req,out,expected,ns=acts[tuple(solution['plan'][j] for j in scope)]
    for x,v in req.items():inv.setdefault(x,v)
    results=m.evaluate_fixed_inputs(k,t,inv,art,req)
    valid=[r for r in results if r.feasible and dict(r.output_placements)==out and ((dict(r.retained_input_placements) or req)|out)==expected]
    if not valid:
        print('failed',i,[r.diagnostics for r in results],flush=True)
        break
    r=min(valid,key=lambda r:r.latency_ns)
    steps.append(dict(inputs=req,outputs=out,ns=r.latency_ns,table_ns=ns))
    changed={x for x,v in expected.items() if x in inv and inv[x]!=v}
    inv.update(expected)
    future={x for z in p.kernels[i+1:] for x in z.inputs}|set(p.graph_outputs)
    inv={x:v for x,v in inv.items() if x in future}
    art=m.update_artifacts(tensors=t,live_placements=inv,previous_artifacts=art,result_artifacts=dict(r.retained_artifacts),changed_placements=changed)
report=dict(base_ns=base['ns'],table=solution,stats=stats,build_s=built-start,solve_s=solved-built,replay_s=time.monotonic()-solved,steps=steps,replay_ns=sum(x['ns'] for x in steps) if len(steps)==len(groups) else None)
dest.write_text(json.dumps(report,default=lambda x:x.to_dict(),indent=2))
