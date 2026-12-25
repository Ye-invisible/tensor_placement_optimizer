from independent_layer0 import session, root, names, m, json, thaw
from itertools import product
import multiprocessing as mp

out=root/'vector_cuts'
out.mkdir(exist_ok=True)
targets={'input_norm','q_norm','latent_store','q_rope','cache_store','score_topk','post_attention_norm','add'}
groups=[]
owners={}
for n,s in zip(names,m._segments):
    if n in targets:
        for op in s.operations:
            owners[len(groups)]=n
            groups.append((op.id,))
    else:
        groups.append(tuple(o.id for o in s.operations))
p,d,model=session.build_group_problem(tuple(groups))
model=model.for_placement_domains(d)
t=p.tensors_by_id
def probe(i):
    k=p.kernels[i]
    def dom(x):
        return model.supported_placements_for(t[x],d.placements_for(t[x]))
    extra={v.tensor_id for v in model._segments[i].root_values}-set(k.inputs)
    side={x:next(v for v in dom(x) if thaw(v.attributes)['owner']=='core0') for x in extra}
    opts=[[v for v in dom(x) if thaw(v.attributes)['owner']=='all_cores'] for x in k.inputs]
    rows=[]
    errors=set()
    count=0
    for vs in product(*opts):
        req=dict(zip(k.inputs,vs))
        count+=1
        res=model.evaluate_fixed_inputs(k,t,side|req,{},req)
        for r in res:
            if r.feasible:
                stats=thaw(r.metrics)['xpu_metrics']
                cores=len(set(stats['compute_mapping'].get('members',{}).values()))
                if cores>1:
                    rows.append(dict(ns=r.latency_ns,cores=cores,inputs=req,outputs=dict(r.output_placements)))
            else:
                errors.add(str(r.diagnostics)[:160])
        if count==1 and any('requires an ordinary' in e or 'requires complete same-shape' in e or 'requires one common tensor shape' in e for e in errors):break
    print(owners[i],groups[i][0],count,len(rows),flush=True)
    return dict(name=owners[i],op=groups[i][0],queries=count,rows=rows,errors=sorted(errors))
if __name__=='__main__':
    with mp.get_context('fork').Pool(8) as pool:
        results=pool.map(probe,owners,chunksize=1)
    (out/'ops.json').write_text(json.dumps(results,default=lambda v:v.to_dict()))
