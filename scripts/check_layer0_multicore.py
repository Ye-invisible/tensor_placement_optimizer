"""Probe ArchLab directly without the independent table builder's prefilter."""
from independent_layer0 import names, p, m, t, domain, out, thaw
import json
from pathlib import Path

report = {}
for i, name in enumerate(names):
    table = json.loads((out / (name + '.json')).read_text())
    if not table['reason'] and name != 'qa':
        continue
    kernel = p.kernels[i]
    extra = {v.tensor_id for v in m._segments[i].root_values} - set(kernel.inputs)
    side = {x: next(v for v in domain(x) if thaw(v.attributes)['owner']=='core0') for x in extra}
    choices = {x:[v for v in domain(x) if thaw(v.attributes)['owner']=='all_cores'] for x in kernel.inputs}
    rows = report[name] = []
    for mode in ('replicated','row_shard','col_shard','full_shard'):
        req = {x:next((v for v in vs if thaw(v.attributes)['mesh_placement']==mode),vs[0])
               for x,vs in choices.items()}
        if any(row['inputs']==req for row in rows):
            continue
        results = m.evaluate_fixed_inputs(kernel,t,side|req,{},req)
        rows.append(dict(inputs=req,results=[dict(feasible=r.feasible, errors=r.diagnostics,
            cores=len(set(thaw(r.metrics)['xpu_metrics']['compute_mapping'].get('members',{}).values())) if r.feasible else None) for r in results]))
    print(name,len(rows),rows[0]['results'],flush=True)
    Path('docs/core_report_01/archlab_probe.json').write_text(json.dumps(report,default=lambda v:v.to_dict(),indent=2))
