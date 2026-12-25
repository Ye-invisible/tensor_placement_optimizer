"""Condition local ArchLab frontiers on the last placement of each input."""
from replay_independent import (rows,names,p,m,t,domain,domains,producers,groups,
                                eliminate,inf,out,json,monotonic)
from functools import lru_cache
from itertools import product
from collections import Counter

@lru_cache(None)
def choice(n,i,field,x):
    raw=rows[n][i][field][x]
    return next(v for v in domain(x) if v.to_dict()==raw)

def build():
    last={}
    factors=[]
    inherit=[]
    counters={}
    for n,k in zip(names,p.kernels):
        prior={x:last[x] for x in k.inputs if x in last}
        scope=tuple(dict.fromkeys(a for a,_ in prior.values()))+(n,)
        costs={}
        identity=set()
        cache={}
        counts=Counter()
        for key in product(*(domains[a] for a in scope)):
            ids=dict(zip(scope,key))
            req={x:choice(n,ids[n],'inputs',x) for x in k.inputs}
            src=dict(req)
            for x,(a,field) in prior.items():
                src[x]=choice(a,ids[a],field,x)
            changed=[x for x in req if req[x]!=src[x]]
            if any(x in producers and groups[producers[x]]==groups[n] for x in changed):
                continue
            row=rows[n][ids[n]]
            if not changed:
                identity.add(key)
                costs[key]=row['ns']
                continue
            q=(tuple(src.values()),tuple(req.values()))
            if q not in cache:
                counts['queries']+=1
                cache[q]=m.evaluate_fixed_inputs(k,t,src,{},req)
            for r in cache[q]:
                if not r.feasible or {x:v.to_dict() for x,v in r.output_placements}!=row['outputs']:
                    continue
                retained=dict(r.retained_input_placements) or req
                if any(retained[x]!=req[x] for x in req):
                    counts['retained_diff']+=1
                    continue
                costs[key]=min(costs.get(key,inf),r.latency_ns)
        inherit.append((scope,lambda *key,s=identity:0 if key in s else inf))
        factors.append((scope,lambda *key,c=costs:c.get(key,inf)))
        last.update({x:(n,'inputs') for x in k.inputs})
        last.update({x:(n,'outputs') for x in k.outputs})
        counters[n]=dict(counts)
        print(n,counts,len(costs),flush=True)
    return factors,inherit,counters

def summarize(plan):
    live={}
    changes=[]
    for n in names:
        row=rows[n][plan[n]]
        for x,v in row['inputs'].items():
            if x in live and live[x]!=v:
                changes.append(dict(kernel=n,tensor=x,source=live[x],requested=v))
        live.update(row['inputs'])
        live.update(row['outputs'])
    return changes


if __name__=='__main__':
    start=monotonic()
    factors,inherit,counts=build()
    report=dict(counts=counts,runs={})
    for label,terms in [('inherit',factors+inherit),('optimized',factors)]:
        solution=eliminate(domains,terms)
        solution['changes']=summarize(solution['plan'])
        report['runs'][label]=solution
        print(label,solution['cost'],len(solution['changes']),flush=True)
    report['seconds']=monotonic()-start
    (out/'inherit_comparison.json').write_text(json.dumps(report,indent=2))
