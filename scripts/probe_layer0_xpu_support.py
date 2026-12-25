"""Test all offered all-core layouts on each input, replicating other inputs."""
import json
from pathlib import Path
from independent_layer0 import names, p, m, t, domain, thaw


def probe(i):
    k = p.kernels[i]
    extra = {v.tensor_id for v in m._segments[i].root_values} - set(k.inputs)
    side = {x:next(v for v in domain(x) if thaw(v.attributes)['owner']=='core0') for x in extra}
    choices = {x:[v for v in domain(x) if thaw(v.attributes)['owner']=='all_cores'] for x in k.inputs}
    base = {x:next(v for v in vs if thaw(v.attributes)['mesh_placement']=='replicated')
            for x,vs in choices.items()}
    requests = [base] + [base | {x:v} for x,vs in choices.items() for v in vs if v != base[x]]
    # Include matched layouts for the residual add.
    if names[i] == 'add':
        for pair in zip(*choices.values(), strict=True):
            req = dict(zip(k.inputs,pair))
            if req not in requests:
                requests.append(req)
    for req in requests:
        results = m.evaluate_fixed_inputs(k,t,side|req,{},req)
        records = []
        for r in results:
            metrics = thaw(r.metrics)['xpu_metrics'] if r.feasible else {}
            cores = set(metrics.get('compute_mapping',{}).get('members',{}).values())
            records.append(dict(feasible=r.feasible,cores=len(cores),errors=r.diagnostics,
                                ns=r.latency_ns if r.feasible else None))
        yield dict(inputs=req,results=records)


if __name__ == '__main__':
    with Path('docs/core_report_02/probes.jsonl').open('w') as f:
        for i,name in enumerate(names):
            rows = list(probe(i))
            print(name,len(rows),sum(any(r['cores']==16 for r in a['results']) for a in rows),flush=True)
            for row in rows:
                print(json.dumps(dict(kernel=name,**row),default=lambda v:v.to_dict()),file=f,flush=True)
