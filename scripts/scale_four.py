"""PYTHONPATH=src .venv-pt2/bin/python scripts/scale_four.py 128"""
import torch, itertools
from torch.fx import Graph, GraphModule
import json
import sys
from pathlib import Path
from tensor_placement_optimizer.model import thaw
from run_layer0_once import ArchlabOptimizationSession, parse_optimization_request

root=Path('artifacts/heads_one512')
baseline=json.loads((root/'profile_grouped_local_cached.json').read_text())
size=int(sys.argv[1])
out=Path('artifacts/scale_four')
out.mkdir(exist_ok=True)
extra={'xroof.card.json':''}
model=torch.export.load(root/'layer0.pt2',extra_files=extra).module()
g=Graph()
env={}
for node in model.graph.nodes:
    if node.name in ('einsum','einsum_1','einsum_2') or node.op in ('placeholder','get_attr') or node.op=='call_function':
        env[node]=g.node_copy(node,lambda x:env[x])
    if node.name=='einsum_2':
        break
g.output(tuple(v for k,v in env.items() if k.name in ('einsum','einsum_1','einsum_2')))
gm=GraphModule(model,g)
gm.graph.eliminate_dead_code()
gm.recompile()
path=out/f'{size}.pt2'
extra['xroof.card.json']=extra['xroof.card.json'].replace('[32, 512]',f'[{size}, 512]')
torch.export.save(torch.export.export(gm,(torch.ones(size,512,dtype=torch.bfloat16),)),path,extra_files=extra)
probes=json.loads((root/'projection16.json').read_text())
session=ArchlabOptimizationSession.from_request(parse_optimization_request(dict(schema_version=2,
    source=str(path.resolve()),hardware='A4E',output_policy='retain')),
    source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
from archlab.application.card_stage_chain import ImportedCardStage
from archlab.application.card_stage_partition import partition_imported_card_stage
program=session.source.program
ops=program.operations
print([o.outputs for o in ops],flush=True)
names=baseline['groups'][:4]
assert len(ops)==21
# Keep the two downstream norms in a final, untimed group for liveness.
partition=partition_imported_card_stage(ImportedCardStage(program,program.external_tensor_ids),
    handoff_memory='dram',operation_groups=(tuple(o.id for o in ops[:6]),*((o.id,) for o in (ops[6],ops[13],ops[20]) ), tuple(o.id for o in ops[7:13]+ops[14:20])))
p,d,m=session._build_physical_partition(partition,'segment')
m=m.for_placement_domains(d)
t=p.tensors_by_id
def decode(n,v):
    v=json.loads(json.dumps(v).replace("c_lifted","b_lifted"))
    return next(x for x in d.placements_for(t[n]) if all(x.to_dict()["attributes"][key]==val for key,val in v["attributes"].items() if key!="local_shape"))
options={}
for name, rows in probes.items():
    valid=[r for r in rows if r['ns'] and r['complete'] and len(set(r['mapping'].get('members',{}).values()))==16]
    options[name]=min(valid,key=lambda r:r['ns'])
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
        req={n:decode(n,raw[n.replace("b_lifted","c_lifted")]) for n in k.inputs}
        for n,v in req.items():
            if n not in inventory:
                assert n in p.graph_inputs
                inventory[n]=v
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
for bits in itertools.product((0,1),repeat=3):
    plan=dict(zip(names[1:],bits))
    steps,_,error=replay(plan)
    ns=None if error else sum(x['ns'] for x in steps)
    print(bits,ns,error,flush=True)
    history.append(dict(plan=plan,steps=steps,error=error,ns=ns))
    path.with_suffix('.json').write_text(json.dumps(history,indent=2,default=str))
