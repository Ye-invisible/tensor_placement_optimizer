"""ArchLab replay of candidates from saved 4x4 projection probes."""
import json
from math import inf
from layer0_boundaries import GROUPS
import sys
from pathlib import Path
from time import monotonic
from tensor_placement_optimizer.branch_dp import eliminate
from tensor_placement_optimizer.model import thaw
from run_layer0_once import ArchlabOptimizationSession, parse_optimization_request, separate_launches

start=monotonic()
root=Path('artifacts/heads_one512')
baseline=json.loads((root/'profile_grouped_local_cached.json').read_text())
probes=json.loads((root/'projection16.json').read_text())
session=ArchlabOptimizationSession.from_request(parse_optimization_request(dict(schema_version=2,
    source=str((root/'layer0.pt2').resolve()),hardware='A4E',output_policy='retain')),
    source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
names,(p,d,m)=separate_launches(session)
assert names==baseline['groups']
m=m.for_placement_domains(d)
t=p.tensors_by_id
def decode(n,v):
    return next(x for x in d.placements_for(t[n]) if x.to_dict()==v)
options={}
for name, rows in probes.items():
    valid=[r for r in rows if r['ns'] and r['complete'] and len(set(r['mapping'].get('members',{}).values()))==16]
    options[name]=min(valid,key=lambda r:r['ns'])
domains={n:(0,1) for n in options}
factors=[]
for n,step in zip(names,baseline['steps']):
    if n in options:
        factors.append(((n,),lambda x,n=n,step=step:options[n]['ns'] if x else step['ns']))
    else:
        factors.append(((),lambda step=step:step['ns']))
groups={n:i for i,(_,_,label) in enumerate(GROUPS) for n in label.split()}
groups['index_k']=groups['index_k_gate']
producer={n:groups[name] for name,k in zip(names,p.kernels) for n in k.outputs}
restricted='--open' not in sys.argv
cache={}
queries=0
def replay(plan):
    global queries
    steps=[]
    inventory={}
    artifacts={}
    prefix=[]
    for i,(name,k) in enumerate(zip(names,p.kernels)):
        if name in plan:
            prefix.append(name)
        key=(i,tuple(plan[n] for n in prefix))
        if key in cache:
            inventory,artifacts,step=cache[key]
            inventory=inventory.copy()
            artifacts=artifacts.copy()
            steps.append(step)
            continue
        raw=options[name]['inputs'] if plan.get(name) else baseline['steps'][i]['requested']
        req={n:decode(n,raw[n]) for n in k.inputs}
        for n,v in req.items():
            if n not in inventory:
                assert n in p.graph_inputs
                inventory[n]=v
        if restricted:
            for n in req:
                if producer.get(n)==groups[name]:
                    req[n]=inventory[n]
        queries+=1
        res=m.evaluate_fixed_inputs(k,t,inventory,artifacts,req)
        feasible=[x for x in res if x.feasible]
        if plan.get(name):
            feasible=[x for x in feasible if len(set(thaw(x.metrics)['xpu_metrics']['compute_mapping'].get('members',{}).values()))==16]
        if not feasible:
            return steps,prefix,dict(kernel=name,reason=[r.diagnostics for r in res][:3])
        r=min(feasible,key=lambda x:x.latency_ns)
        metrics=thaw(r.metrics)['xpu_metrics']
        step=dict(name=name,ns=r.latency_ns,complete=metrics['compute_timing_complete'],
                  cores=len(set(metrics['compute_mapping'].get('members',{}).values())),
                  conversions=[n for n in req if req[n]!=inventory[n]],digest=r.evidence_digest)
        steps.append(step)
        updates={**(dict(r.retained_input_placements) or req),**dict(r.output_placements)}
        changed={n for n,v in updates.items() if n in inventory and inventory[n]!=v}
        inventory.update(updates)
        future={n for later in p.kernels[i+1:] for n in later.inputs}|set(p.graph_outputs)
        inventory={n:v for n,v in inventory.items() if n in future}
        artifacts=m.update_artifacts(tensors=t,live_placements=inventory,previous_artifacts=artifacts,
            result_artifacts=dict(r.retained_artifacts),changed_placements=changed)
        cache[key]=(inventory.copy(),artifacts.copy(),step)
    return steps,prefix,None
history=[]
for _ in range(16):
    result=eliminate(domains,factors)
    plan=result['plan']
    steps,prefix,error=replay(plan)
    history.append(dict(plan=plan,estimate=result['cost'],steps=steps,error=error))
    print(plan,len(steps),sum(x['ns'] for x in steps),error,flush=True)
    (root/('branch_grouped.json' if restricted else 'branch_open.json')).write_text(json.dumps(dict(queries=queries,elapsed=monotonic()-start,history=history),indent=2))
    if not error:
        prefix=list(plan)
    bad=tuple(plan[n] for n in prefix)
    factors.append((prefix,lambda *v,bad=bad:inf if v==bad else 0))
