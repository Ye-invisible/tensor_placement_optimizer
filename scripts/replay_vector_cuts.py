from probe_vector_cuts import *
from tensor_placement_optimizer.partition_search import contraction_groups
from archlab.ir.semantic import SemanticKind
ref=json.loads((root/'cold01/reports/automatic.json').read_text())['verified']
ops={o['op']:o['rows'] for o in json.loads((out/'ops.json').read_text()) if o['rows']}
def test(arg):
    target,multi=arg
    blocks=[]
    rows=[]
    it=iter(ref['steps'])
    for n,s in zip(names,m._segments):
        for g in contraction_groups([s],SemanticKind.CONTRACTION,{0} if n in ref['split'] else set()):
            base=next(it)
            cuts={0,len(g)}
            if n==target:
                for j,x in enumerate(g):
                    if x in ops and (not isinstance(multi,str) or x==multi):cuts.update([j,j+1])
            for a,b in zip(sorted(cuts),sorted(cuts)[1:]):
                sub=g[a:b]
                blocks.append(sub)
                rows.append(min(ops[sub[0]],key=lambda r:r['ns']) if multi and (not isinstance(multi,str) or sub[0]==multi) and n==target and sub[0] in ops else base)
    p,d,model=session.build_group_problem(tuple(blocks))
    model=model.for_placement_domains(d)
    t=p.tensors_by_id
    live,arts,steps={}, {}, []
    for i,k in enumerate(p.kernels):
        row=rows[i]
        req={}
        for x in k.inputs:
            def match(v):
                if x in row['inputs']:return v.to_dict()==row['inputs'][x]
                return thaw(v.attributes)['owner']=='core0'
            req[x]=next(v for v in d.placements_for(t[x]) if match(v))
            if x not in live:
                assert x in p.graph_inputs
                live[x]=req[x]
        res=model.evaluate_fixed_inputs(k,t,live,arts,req)
        ok=[r for r in res if r.feasible and (dict(r.retained_input_placements) or req)==req and all(
            v.to_dict()==row['outputs'][x] if x in row['outputs'] else thaw(v.attributes)['owner']=='core0' for x,v in r.output_placements)]
        if not ok:
            return dict(error=blocks[i],reason=str([r.diagnostics for r in res])[:250])
        r=min(ok,key=lambda r:r.latency_ns)
        steps.append(dict(op=blocks[i][0],ns=r.latency_ns,changes=[x for x in req if live[x]!=req[x]],cores=len(set(thaw(r.metrics)['xpu_metrics']['compute_mapping'].get('members',{}).values()))))
        updates=req|dict(r.output_placements)
        changed={x for x in updates if x in live and updates[x]!=live[x]}
        needed=set(p.graph_outputs).union(*(set(j.inputs) for j in p.kernels[i+1:]))
        live={x:v for x,v in (live|updates).items() if x in needed}
        arts=model.update_artifacts(tensors=t,live_placements=live,previous_artifacts=arts,result_artifacts=dict(r.retained_artifacts),changed_placements=changed)
        for obj,args in [(d,(t,live)),(model,(t,live,arts))]:
            check=getattr(obj,'validate_live_state',None)
            if check and not check(*args):return dict(error=blocks[i],reason='live state')
    return dict(ns=sum(r['ns'] for r in steps),steps=steps)

if __name__=='__main__':
    tasks=[(n,b) for n,s in zip(names,m._segments) if any(o.id in ops for o in s.operations) for b in [False,True]]
    with mp.get_context('fork').Pool(10) as pool:
        results=pool.map(test,tasks)
    for t,r in zip(tasks,results):print(t,r.get('ns',r))
    (out/'layer.json').write_text(json.dumps([dict(name=n,multi=b,**r) for (n,b),r in zip(tasks,results)],indent=2))
