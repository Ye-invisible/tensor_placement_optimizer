from layer0_boundaries import GROUPS,partition_groups
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.request import parse_optimization_request
from tensor_placement_optimizer.physical_dp import optimize_physical_placements
from pathlib import Path
import signal,json,sys
from unittest.mock import patch
from collections import Counter
out=Path('artifacts/small512_bf16')
mode=sys.argv[1]
s=ArchlabOptimizationSession.from_request(parse_optimization_request(dict(schema_version=2,source=str((out/'layer0.pt2').resolve()),hardware='A4E',output_policy='retain')),source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
ops=s.source.program.operations
assert len(ops)==729 and all(v in ops[i].outputs for i,v,_ in GROUPS)
_,(p,d,m)=partition_groups(s)
m=m.for_placement_domains(d)
prefix = '--prefix' in sys.argv
if prefix:
    from dataclasses import replace
    keys={t for k in p.kernels[:2] for t in k.inputs+k.outputs}
    p=replace(p,kernels=p.kernels[:2],graph_inputs=tuple(t for t in p.graph_inputs if t in keys),
              graph_outputs=('mul_1','einsum'),initial_placements=tuple(x for x in p.initial_placements if x[0] in keys))
stats={}
layers=[]
provider=m.evaluate_fixed_inputs
def observe(k,*args,**kw):
    row=stats.setdefault(k.id,Counter())
    if not row: print(mode,k.id,flush=True)
    results=provider(k,*args,**kw)
    row['queries']+=1
    for r in results:
        if r.feasible:
            row[str([(n,v.to_dict()['attributes']['storage_domain']) for n,v in r.output_placements])]+=1
        else: row[str(r.diagnostics)[:95]]+=1
    return results
def timeout(*_):
    raise TimeoutError('120s')
signal.signal(signal.SIGALRM,timeout)
signal.alarm(120)
try:
    with patch.object(m,'evaluate_fixed_inputs',observe):
        r=optimize_physical_placements(p,d,m,kernel_groups=(0,)*len(p.kernels) if mode=='connect' else None,initial_input_policy='preplaced',transition_preselection=True,mapping_baseline_pruning=True,layer_statistics=layers)
        status=[dict(ns=x.latency_ns,outputs={k:v.to_dict()["attributes"]["storage_domain"] for k,v in x.output_placements}) for x in r.decisions]
except (TimeoutError,ValueError) as e: status=str(e)
finally: signal.alarm(0)
print(status)
(out/(mode+('_prefix' if prefix else '')+'.json')).write_text(json.dumps(dict(status=status,stats=stats,layers=layers),indent=2))
