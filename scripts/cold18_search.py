"""Screen all Layer 0 partitions with automatic placement trials."""
import time
start=time.monotonic()
import multiprocessing as mp
from independent_layer0 import session, root, names, m, json, thaw
from tensor_placement_optimizer.partition_search import contraction_groups
from archlab.ir.semantic import SemanticKind
from itertools import product

import sys
from pathlib import Path
tables=Path(sys.argv[1])
out=tables/'reports' 
out.mkdir(exist_ok=True)
segments=m._segments
C=SemanticKind.CONTRACTION
eligible=[n for n,s in zip(names,segments) if len(s.operations)>1 and any(o.kind==C for o in s.operations)]
def read(name):
    return json.loads((tables/(name+'.json')).read_text())

def inherit():
    from tensor_placement_optimizer.branch_dp import eliminate
    from math import inf
    rows={n:read(n)['rows'] for n in names}
    domains={n:range(len(rs)) for n,rs in rows.items()}
    last={}
    factors=[]
    for n,rs in rows.items():
        factors.append(((n,),lambda i,n=n:rows[n][i]['ns']))
        for x in rs[0]['inputs']:
            if x in last:
                a,f=last[x]
                factors.append(((a,n),lambda i,j,a=a,n=n,f=f,x=x:
                    0 if rows[a][i][f][x]==rows[n][j]['inputs'][x] else inf))
            last[x]=n,'inputs'
        for x in rs[0]['outputs']:
            last[x]=n,'outputs'
    plan=eliminate(domains,factors)['plan']
    return {n:rows[n][plan[n]] for n in names}

original=inherit()
def candidates(split):
    """Generate low-cost distributed alternatives for each split launch."""
    for n in split:
        i=names.index(n)
        seg=segments[i]
        tags=[f'{n}_{j}' for j,op in enumerate(seg.operations)
              if not j or op.kind==C or seg.operations[j-1].kind==C]
        partial=[({}, {})]
        for tag in tags:
            if not (tables/f'{tag}.json').exists():
                continue
            rows=read(tag)['rows']
            multi=[r for r in rows if all(v['attributes']['owner']=='all_cores'
                                          for v in r['outputs'].values())]
            if not multi:
                continue
            extended=[]
            for plan,live in partial:
                def rank(r):
                    return (sum(x in live and live[x]!=v for x,v in r['inputs'].items()), r['ns'])
                best=sorted(multi,key=(lambda r:r["ns"]) if tag==tags[-1] else rank)
                # Keep ties for shared inputs and up to three layouts for a reshard.
                for r in best[:3]:
                    if tag!=tags[-1] and not rank(best[0])[0] and rank(r)!=rank(best[0]):
                        continue
                    extended.append((plan|{tag:r},live|r['inputs']|r['outputs']))
            partial=extended[:24]
        for plan,_ in partial:
            if plan:
                yield plan


def replay(split,mode):
    indices={names.index(n) for n in split}
    groups=contraction_groups(segments,C,indices)
    labels=[]
    for i,(n,s) in enumerate(zip(names,segments)):
        labels.extend([n]*len(contraction_groups([s],C,{0} if i in indices else set())))
    p,d,model=session.build_group_problem(groups)
    model=model.for_placement_domains(d)
    t=p.tensors_by_id
    live,arts,steps={}, {}, []
    for i,(n,k) in enumerate(zip(labels,p.kernels)):
        tag=n
        if n in split:
            first=groups[i][0]
            pos=next(j for j,o in enumerate(segments[names.index(n)].operations) if o.id==first)
            tag=f'{n}_{pos}'
        row=mode.get(tag,original[n])
        if tag not in mode and n in split and (tables/f'{tag}.json').exists():
            local=read(tag)['rows']
            cores=[r for r in local if all(v['attributes']['owner']=='core0' for v in r['outputs'].values())]
            if cores:
                row=min(cores,key=lambda r:(sum(v['attributes']['owner']!='core0' for x,v in r['inputs'].items() if x in live),r['ns']))
        req={}
        for x in k.inputs:
            choices=d.placements_for(t[x])
            if x in live and tag not in mode and (
                    x not in row['inputs'] or live[x].to_dict()['attributes']['owner']!='all_cores'):
                req[x]=live[x]
            elif x in row['inputs']:
                req[x]=next(v for v in choices if v.to_dict()==row['inputs'][x])
            else:
                req[x]=live[x]
            if x not in live:
                assert x in p.graph_inputs
                live[x]=req[x]
        changes=[x for x in req if req[x]!=live[x]]
        results=model.evaluate_fixed_inputs(k,t,live,arts,req)
        ok=[r for r in results if r.feasible and (dict(r.retained_input_placements) or req)==req
            and all((v.to_dict()==row['outputs'][x] if x in row['outputs'] else
                     thaw(v.attributes)['owner']=='core0') for x,v in r.output_placements)]
        if not ok:
            return dict(error=tag,diagnostics=str([r.diagnostics for r in results])[:250])
        r=min(ok,key=lambda r:r.latency_ns)
        steps.append(dict(name=tag,ns=r.latency_ns,changes=changes,
                          inputs={x:v.to_dict() for x,v in req.items()},
                          outputs={x:v.to_dict() for x,v in r.output_placements}))
        updates=req|dict(r.output_placements)
        changed={x for x in updates if x in live and updates[x]!=live[x]}
        needed=set(p.graph_outputs).union(*(set(j.inputs) for j in p.kernels[i+1:]))
        live={x:v for x,v in (live|updates).items() if x in needed}
        arts=model.update_artifacts(tensors=t,live_placements=live,previous_artifacts=arts,
            result_artifacts=dict(r.retained_artifacts),changed_placements=changed)
        for obj,args in [(d,(t,live)),(model,(t,live,arts))]:
            check=getattr(obj,'validate_live_state',None)
            if check and not check(*args):
                return dict(error=tag,diagnostics='live state check')
    return dict(split=split,mode=list(mode),ns=sum(s['ns'] for s in steps),steps=steps)

def probe(n):
    result=replay([n],{})
    print(n,result.get('ns'),result.get('error'),result.get('diagnostics'),flush=True)
    (out/(n+'.json')).write_text(json.dumps(result,indent=2))
    return result
if __name__=='__main__':
    import sys
    if "--reuse" in sys.argv:
        measurements={n:json.loads((out/(n+".json")).read_text()) for n in eligible}
    else:
        with mp.get_context('fork').Pool(6) as pool:
            measurements=dict(zip(eligible,pool.map(probe,eligible)))
    baseline=replay([], {})
    original_ns=baseline['ns']
    (out/'original.json').write_text(json.dumps(baseline,indent=2))
    trials=[]
    for flags in product([False,True],repeat=len(eligible)):
        split=[n for n,flag in zip(eligible,flags) if flag]
        if any('error' in measurements[n] for n in split):
            continue
        estimate=original_ns+sum(measurements[n]['ns']-original_ns for n in split)
        trials.append(dict(split=split,inherit_ns=estimate))
    split=min(trials,key=lambda r:r['inherit_ns'])['split']
    options=[{},*candidates(split)]
    shared={}
    for n in names:
        if n in split:
            continue
        multi=sorted([r for r in read(n)['rows'] if all(v['attributes']['owner']=='all_cores' for v in r['outputs'].values())],key=lambda r:r['ns'])
        options.extend({n:r} for r in multi[:2])
        if multi:
            shared.setdefault(next(iter(multi[0]['inputs'])),[]).append((n,multi))
    for group in shared.values():
        if len(group)>1:
            for j in range(2):
                options.append({n:rs[j] for n,rs in group if j<len(rs)})

    print('screened',len(trials),split,'plans',len(options))
    with mp.get_context('fork').Pool(min(10,len(options))) as pool:
        results=pool.starmap(replay,[(split,plan) for plan in options])
    verified=min([dict(ns=original_ns,split=[],placements=original)]+
                 [r for r in results if 'ns' in r],key=lambda r:r['ns'])
    report=dict(original_ns=original_ns,trials=trials,verified=verified,
                placement_trials=results,seconds=time.monotonic()-start)
    (out/'automatic.json').write_text(json.dumps(report,indent=2))
    print([r.get('ns',r.get('error')) for r in results],verified['ns'])
