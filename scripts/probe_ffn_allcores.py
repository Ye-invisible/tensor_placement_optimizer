"""Enumerate all-core FFN input pairs and measure simulated active clusters."""
import sys, json, itertools, re
from pathlib import Path
import yaml
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.model import thaw
from tensor_placement_optimizer.request import parse_optimization_request

def active(m):
    return sorted({r['resource_id'].split('/')[0] for r in m['resource_occupancy']
                   if r['busy_capacity_ns'] and re.fullmatch(r'cluster_r\d+c\d+/(tensor|vector)',r['resource_id'])})

if __name__=='__main__':
    f=Path('artifacts/ffn11/m512.yaml').resolve()
    req=parse_optimization_request(yaml.safe_load(f.read_text()),base_dir=f.parent)
    s=ArchlabOptimizationSession.from_request(req,source_root=Path(sys.argv[1]).resolve())
    p,d,m=s.build_physical_kernel_cut_problem()
    for i in (1,3,6,0,10):
        k=p.kernels[i]
        opts=[]
        for n in k.inputs:
            t=p.tensors_by_id[n]
            opts.append([x for x in m.supported_placements_for(t,d.placements_for(t))
                         if thaw(x.attributes)['owner']=='all_cores'])
        for combo in itertools.product(*opts):
            ins=dict(zip(k.inputs,combo))
            results=m.evaluate_fixed_inputs(k,p.tensors_by_id,ins,{},ins)
            best=min((r for r in results if r.feasible),key=lambda r:r.latency_ns,default=None)
            row=dict(kernel=i,inputs={n:thaw(x.attributes) for n,x in ins.items()})
            if best:
                metrics=thaw(best.metrics)['xpu_metrics']
                row.update(ns=best.latency_ns,active=active(metrics),complete=metrics['compute_timing_complete'],output=metrics['compute_mapping']['output_placements'])
            else:
                row.update(reasons=[msg for r in results for msg in r.diagnostics])
            print(json.dumps(row),flush=True)
