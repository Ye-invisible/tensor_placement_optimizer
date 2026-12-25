import independent_layer0 as L
from tensor_placement_optimizer.partition_search import contraction_groups
from archlab.ir.semantic import SemanticKind
import multiprocessing as mp
import json
from pathlib import Path
import sys
out=Path(sys.argv[1])
out.mkdir()
orig=L.names
segs=L.m._segments
C=SemanticKind.CONTRACTION
def run(i):
    k=L.p.kernels[i]
    name=L.names[i]
    L.build(i)
    data=json.loads((out/(name+'.json')).read_text())
    if not data['reason']: return
    def pick(x,owner):
        return next((v for v in L.domain(x) if L.thaw(v.attributes)['owner']==owner and L.thaw(v.attributes)['mesh_placement']=='replicated'),L.domain(x)[0])
    req={x:pick(x,'all_cores') for x in k.inputs}
    side={v.tensor_id:pick(v.tensor_id,'core0') for v in L.m._segments[i].root_values if v.tensor_id not in req}
    res=L.m.evaluate_fixed_inputs(k,L.t,side|req,{},req)
    data['replicated_probe']=[(r.feasible,str(r.diagnostics)) for r in res]
    (out/(name+'.json')).write_text(json.dumps(data))
L.out=out
with mp.get_context('fork').Pool(12) as pool:
    a=pool.map_async(run,range(len(orig)),chunksize=1)
    idx={i for i,s in enumerate(segs) if len(s.operations)>1 and any(o.kind==C for o in s.operations)}
    g=contraction_groups(segs,C,idx)
    L.names=[]
    for i,s in enumerate(segs):
        for j,o in enumerate(s.operations):
            if not j or i in idx and (o.kind==C or s.operations[j-1].kind==C):
                L.names.append(orig[i]+'_'+str(j) if i in idx else orig[i])
    L.p,L.d,L.m=L.session.build_group_problem(g)
    L.m=L.m.for_placement_domains(L.d)
    L.t=L.p.tensors_by_id
    with mp.get_context('fork').Pool(8) as extra:
        extra.map(run,[i for i,n in enumerate(L.names) if n not in orig and (len(g[i])==1 or len(segs[orig.index(n.rsplit('_',1)[0])].operations)<25)],chunksize=1)
    a.get()
