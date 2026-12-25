"""Layer 0 local launch frontiers, then factor elimination and serial replay."""
import json
from itertools import product
from pathlib import Path
from time import monotonic
from math import prod, inf
from layer0_boundaries import GROUPS, separate_launches
from tensor_placement_optimizer.model import thaw
from tensor_placement_optimizer.branch_dp import eliminate
from run_launch7 import ArchlabOptimizationSession,parse_optimization_request

root=Path('artifacts/heads_one512')
out=root/'independent'
out.mkdir(exist_ok=True)
session=ArchlabOptimizationSession.from_request(parse_optimization_request(dict(
    schema_version=2,source=str((root/'layer0.pt2').resolve()),hardware='A4E',output_policy='retain')),
    source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
names,(p,d,m)=separate_launches(session)
m=m.for_placement_domains(d)
t=p.tensors_by_id
groups={n:i for i,(_,_,label) in enumerate(GROUPS) for n in label.split()}
groups['index_k']=groups['index_k_gate']
def domain(n):
    return m.supported_placements_for(t[n],d.placements_for(t[n]))

def build(i):
    from archlab.application.placed_block_pointwise import _plain_map, UnsupportedPlacementContract
    from archlab.ir.semantic import SemanticKind
    k=p.kernels[i]
    path=out/(names[i]+'.json')
    if path.exists():
        return
    start=monotonic()
    seg=m._segments[i]
    domains={n:domain(n) for n in k.inputs}
    size=prod(map(len,domains.values()))
    reason=None
    if any(o.kind==SemanticKind.CONTRACTION for o in seg.operations):
        if len(seg.operations)>1:
            reason='multi-operation matrix'
    else:
        try:
            for o in seg.operations:
                _plain_map(o)
        except UnsupportedPlacementContract as e:
            reason=str(e)
    if reason:
        domains={n:[v for v in vs if thaw(v.attributes)['storage_domain']!='all-core-rsram']
                 for n,vs in domains.items()}
    extra={v.tensor_id for v in seg.root_values}-set(k.inputs)
    side={n:next(v for v in domain(n) if thaw(v.attributes)['storage_domain']=='core0-rsram') for n in extra}
    rows=[]
    queries=0
    for vs in product(*domains.values()):
        req=dict(zip(domains,vs))
        queries+=1
        for r in m.evaluate_fixed_inputs(k,t,side|req,{},req):
            if r.feasible:
                rows.append(dict(inputs=req,outputs=dict(r.output_placements),ns=r.latency_ns))
    report=dict(name=names[i],raw=size,reason=reason,queries=queries,rows=rows,seconds=monotonic()-start)
    path.write_text(json.dumps(report,default=lambda x:x.to_dict()))
    print(names[i],size,queries,len(rows),flush=True)

if __name__=='__main__':
    import sys
    for i in map(int,sys.argv[1:]):
        build(i)
