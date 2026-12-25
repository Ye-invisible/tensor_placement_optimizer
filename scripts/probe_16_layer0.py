"""Independent projection probes, not an end-to-end plan."""
from run_layer0_once import *
from itertools import product
from tensor_placement_optimizer.model import thaw

source=Path('artifacts/heads_one512/layer0.pt2').resolve()
s=ArchlabOptimizationSession.from_request(parse_optimization_request(dict(
    schema_version=2,source=str(source),hardware='A4E',output_policy='retain')),
    source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
names,(p,d,m)=separate_launches(s)
m=m.for_placement_domains(d)
reports={}
for name in ('qa','kv','kpe','output'):
    i=names.index(name)
    k=p.kernels[i]
    def choices(t):
        v=p.tensors_by_id[t]
        return m.supported_placements_for(v,d.placements_for(v))
    extra={v.tensor_id for v in m._segments[i].root_values}-set(k.inputs)
    other={t:next(v for v in choices(t) if thaw(v.attributes)['storage_domain']=='core0-rsram') for t in extra}
    rows=[]
    for combo in product(*map(choices,k.inputs)):
        stores={thaw(v.attributes)['storage_domain'] for v in combo}
        if stores not in ({'core0-rsram'},{'all-core-rsram'}): continue
        inputs=dict(zip(k.inputs,combo))
        results=m.evaluate_fixed_inputs(k,p.tensors_by_id,other|inputs,{},inputs)
        for r in results:
            metrics=thaw(r.metrics) if r.feasible else {}
            x=metrics.get('xpu_metrics',{})
            rows.append(dict(inputs=inputs,domain=next(iter(stores)),ns=r.latency_ns if r.feasible else None,
                outputs=dict(r.output_placements),mapping=x.get('compute_mapping'),complete=x.get('compute_timing_complete'),errors=r.diagnostics))
    reports[name]=rows
    print(name,len(rows),sum(r['ns'] is not None for r in rows),flush=True)
    source.with_name('projection16.json').write_text(json.dumps(reports,default=lambda x:x.to_dict(),indent=2))
