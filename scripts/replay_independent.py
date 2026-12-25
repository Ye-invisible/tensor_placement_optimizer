"""Score independent local tables. Replay selected plans with full custody."""
from independent_layer0 import names,p,d,m,t,groups,out,domain,thaw,eliminate,inf,json,monotonic

start=monotonic()
tables={n:json.loads((out/(n+'.json')).read_text()) for n in names}
rows={n:tbl['rows'] for n,tbl in tables.items()}
domains={n:range(len(v)) for n,v in rows.items()}
producers={t:n for n,k in zip(names,p.kernels) for t in k.outputs}
def solve(allow_moves):
    factors=[]
    for n,k in zip(names,p.kernels):
        factors.append(((n,),lambda i,n=n:rows[n][i]['ns']))
        for tensor in k.inputs:
            a=producers.get(tensor)
            if a is None or (allow_moves and groups[a]!=groups[n]):
                continue
            def same(i,j,a=a,n=n,tensor=tensor):
                return 0 if rows[a][i]['outputs'][tensor]==rows[n][j]['inputs'][tensor] else inf
            factors.append(((a,n),same))
    return eliminate(domains,factors)

def replay(plan):
    inventory={}
    artifacts={}
    steps=[]
    for i,(n,k) in enumerate(zip(names,p.kernels)):
        record=rows[n][plan[n]]
        req={x:next(v for v in domain(x) if v.to_dict()==raw) for x,raw in record['inputs'].items()}
        for x,v in req.items():
            if x not in inventory:
                assert x in p.graph_inputs
                inventory[x]=v
            if x in producers and groups[producers[x]]==groups[n]:
                assert inventory[x]==v
        res=m.evaluate_fixed_inputs(k,t,inventory,artifacts,req)
        ok=[r for r in res if r.feasible and {x:v.to_dict() for x,v in r.output_placements}==record['outputs']]
        if not ok:
            return dict(error=n,diagnostics=[r.diagnostics for r in res],steps=steps)
        r=min(ok,key=lambda r:r.latency_ns)
        stats=thaw(r.metrics)['xpu_metrics']
        steps.append(dict(name=n,ns=r.latency_ns,cores=len(set(stats['compute_mapping'].get('members',{}).values())),
                          complete=stats['compute_timing_complete'],conversions=[x for x in req if req[x]!=inventory[x]]))
        updates={**(dict(r.retained_input_placements) or req),**dict(r.output_placements)}
        changed={x for x,v in updates.items() if x in inventory and inventory[x]!=v}
        inventory.update(updates)
        live={x for later in p.kernels[i+1:] for x in later.inputs}|set(p.graph_outputs)
        inventory={x:v for x,v in inventory.items() if x in live}
        artifacts=m.update_artifacts(tensors=t,live_placements=inventory,previous_artifacts=artifacts,
            result_artifacts=dict(r.retained_artifacts),changed_placements=changed)
    return dict(ns=sum(x['ns'] for x in steps),steps=steps)

if __name__ == '__main__':
    report=dict(queries=sum(x['queries'] for x in tables.values()),runs=[])
    for allow in (True,False):
        sol=solve(allow)
        result=replay(sol['plan'])
        report['runs'].append(dict(allow=allow,solution=sol,result=result))
        report['seconds']=monotonic()-start
        (out/'replay.json').write_text(json.dumps(report,indent=2))
        print(allow,sol['cost'],result.get('ns'),result.get('error'),flush=True)
