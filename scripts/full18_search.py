"""Open all launch boundaries. Run after full18_local.py."""
from full18_local import local
from branch_transitions import choice, summarize, rows, domains, names, p, t, m, eliminate, inf, out
from collections import Counter
from itertools import product
import json
import time

def validate(plan):
    live, artifacts, steps = {}, {}, []
    for i, (n,k) in enumerate(zip(names,p.kernels)):
        req = {x:choice(n,plan[n],'inputs',x) for x in k.inputs}
        for x in req:
            if x not in live:
                assert x in p.graph_inputs
                live[x] = req[x]
        results = m.evaluate_fixed_inputs(k,t,live,artifacts,req)
        match = [r for r in results if r.feasible and
                 {x:v.to_dict() for x,v in r.output_placements} == rows[n][plan[n]]['outputs']
                 and (dict(r.retained_input_placements) or req)==req]
        if not match:
            raise ValueError(f'live state failed at {n}')
        r = min(match,key=lambda r:r.latency_ns)
        steps.append((n,r.latency_ns))
        updates = req | dict(r.output_placements)
        changed = {x for x in updates if x in live and updates[x]!=live[x]}
        needed = set(p.graph_outputs).union(*(set(j.inputs) for j in p.kernels[i+1:]))
        live = {x:v for x,v in (live|updates).items() if x in needed}
        artifacts = m.update_artifacts(tensors=t,live_placements=live,previous_artifacts=artifacts,
            result_artifacts=dict(r.retained_artifacts),changed_placements=changed)
        for obj,args in [(local.d,(t,live)),(m,(t,live,artifacts))]:
            check = getattr(obj,'validate_live_state',None)
            if check and not check(*args):
                raise ValueError(f'capacity or custody failed at {n}')
    return steps

def run():
    start=time.monotonic()
    scopes, last, costs, moves, stats = {}, {}, {}, {}, Counter()
    for n,k in zip(names,p.kernels):
        prior={x:last[x] for x in k.inputs if x in last}
        scope=tuple(dict.fromkeys(a for a,_ in prior.values()))+(n,)
        scopes[n]=scope
        costs[n]={}
        for key in product(*(domains[a] for a in scope)):
            ids=dict(zip(scope,key))
            req={x:choice(n,key[-1],'inputs',x) for x in k.inputs}
            src=req|{x:choice(a,ids[a],field,x) for x,(a,field) in prior.items()}
            if src==req:
                costs[n][key]=rows[n][key[-1]]['ns']
            else:
                q=(n,tuple(src.items()),tuple(req.items()))
                moves.setdefault(q,[]).append(key)
        last.update({x:(n,'inputs') for x in k.inputs})
        last.update({x:(n,'outputs') for x in k.outputs})

    def solve():
        return eliminate(domains,[(scopes[n],lambda *key,n=n:costs[n].get(key,inf)) for n in names])

    base=solve()
    base['steps']=validate(base['plan'])
    ub=sum(v for _,v in base['steps'])
    assert ub==base['cost']
    print('validated baseline',ub,'unique moves',len(moves))
    pending={}
    def inventory(n,src):
        seg=m._segments[names.index(n)]
        extra={v.tensor_id for v in seg.root_values}-set(src)
        side={}
        for x in extra:
            owners=[a for a in names if x in rows[a][0]["outputs"]]
            a,=owners
            side[x],={choice(a,i,"outputs",x) for i in domains[a]}
        return side|src
    kernels=dict(zip(names,p.kernels))
    identity={}
    for n,k in kernels.items():
        for i,row in enumerate(rows[n]):
            group=tuple(choice(n,i,'inputs',x) for x in k.inputs)
            identity[n,group]=min(row['ns'],identity.get((n,group),inf))
    for q,keys in moves.items():
        n,s,r=q
        src,req=dict(s),dict(r)
        k=kernels[n]
        if m.preflight_inputs(k,t,req) or m.preflight_transition(k,t,inventory(n,src),{},req):
            stats['preflight']+=1
            continue
        est=m.estimate_transition(k,t,inventory(n,src),{},req)
        stats[est.status]+=1
        if est.status=='infeasible':
            continue
        lb=est.lower_bound_ns or 0
        if lb>ub:
            stats['bound']+=1
            continue
        if est.status=='supported' and lb+identity[n,tuple(req.values())]>identity.get((n,tuple(src.values())),inf):
            stats['mapping']+=1
            continue
        for key in keys:
            costs[n][key]=lb
            pending[n,key]=q
    print('preselection',stats)
    # Minimize optimistic costs, resolving only transitions that can beat the incumbent.
    best=base
    while True:
        trial=solve()
        if trial['cost']>=ub:
            break
        plan=trial['plan']
        unresolved=[]
        for n,scope in scopes.items():
            key=tuple(plan[a] for a in scope)
            if (n,key) in pending:
                unresolved.append(pending[n,key])
        if not unresolved:
            trial['steps']=validate(plan)
            assert sum(v for _,v in trial['steps'])==trial['cost']
            best=trial
            break
        for q in unresolved:
            n,s,r=q
            req=dict(r)
            res=m.evaluate_fixed_inputs(kernels[n],t,inventory(n,dict(s)),{},req)
            stats['queries']+=1
            for key in moves[q]:
                pending.pop((n,key))
                costs[n][key]=min((v.latency_ns for v in res if v.feasible
                    and (dict(v.retained_input_placements) or req)==req
                    and {x:y.to_dict() for x,y in v.output_placements}==rows[n][key[-1]]['outputs']),default=inf)
        if stats['queries']%20==0:
            print('queries',stats['queries'],'lower bound',trial['cost'])
    report=dict(inherit=base,optimized=best,changes=summarize(best['plan']),stats=stats,
                unresolved_at_bound=len(set(pending.values())),seconds=time.monotonic()-start,
                placements={n:rows[n][best['plan'][n]] for n in names})
    (out/'result.json').write_text(json.dumps(report,indent=2))
    print('done',ub,best['cost'],stats,report['seconds'])

if __name__=='__main__':
    run()
