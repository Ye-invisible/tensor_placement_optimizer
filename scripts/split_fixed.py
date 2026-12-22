import sys,json,yaml
from pathlib import Path
from dataclasses import asdict
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.request import parse_optimization_request
from tensor_placement_optimizer.model import thaw

f=Path(sys.argv[1]).resolve()
s=ArchlabOptimizationSession.from_request(parse_optimization_request(yaml.safe_load(f.read_text()),base_dir=f.parent),source_root=Path(sys.argv[2]).resolve())
p,d,m=s.build_physical_kernel_cut_problem()
t=p.tensors_by_id
def pick(n,rule):
    axes=[x for x,_ in t[n].shape]
    for x in m.supported_placements_for(t[n],d.placements_for(t[n])):
        a=thaw(x.attributes)
        if rule in ['global','core0']:
            if a['owner']==rule:return x
        elif a['owner']=='all_cores' and a['axis_bindings']=={k:axes[int(v)] for k,v in zip(('row','col'),rule) if v!='R'}:return x
    raise ValueError((n,rule))

def replay(policy):
    inv,art,steps={},{},[]
    for i,k in enumerate(p.kernels):
        def rule(n):
            if n.startswith('p_') and policy=='00':return 'RR'
            if policy=='11' and len(k.inputs)==2 and any(x.startswith('p_') for x in k.inputs):
                return '11' if n.startswith('p_') else 'RR'
            return policy
        req={n:pick(n,rule(n)) for n in k.inputs}
        for n,v in req.items():
            if n not in inv:
                assert n in p.graph_inputs
                inv[n]=v
        rr=m.evaluate_fixed_inputs(k,t,inv,art,req)
        feasible=[r for r in rr if r.feasible]
        if not feasible:return dict(failed=i,reasons=[msg for r in rr for msg in r.diagnostics],steps=steps)
        r=min(feasible,key=lambda x:x.latency_ns)
        out=dict(r.output_placements)
        steps.append(dict(id=i,ns=r.latency_ns,complete=thaw(r.metrics)['xpu_metrics']['compute_timing_complete'],output={n:thaw(v.attributes) for n,v in out.items()},changed_inputs=[n for n in req if req[n]!=inv[n]]))
        old=inv.copy()
        inv.update(dict(r.retained_input_placements) or req)
        inv.update(out)
        art=m.update_artifacts(tensors=t,live_placements=inv,previous_artifacts=art,result_artifacts=dict(r.retained_artifacts),changed_placements={n for n in old if old[n]!=inv[n]})
        future={n for j in p.kernels[i+1:] for n in j.inputs}|set(p.graph_outputs)
        inv={n:v for n,v in inv.items() if n in future}
        art={n:v for n,v in art.items() if n in inv}
    return dict(ns=sum(x['ns'] for x in steps),steps=steps)
data={'kernels':[[k.inputs,k.outputs] for k in p.kernels]}
for policy in ('global','core0','00','11'):
    data[policy]=replay(policy)
    print(policy,data[policy].get('ns'),data[policy].get('failed'),flush=True)
    f.with_suffix('.fixed.json').write_text(json.dumps(data))
k=p.kernels[1]
assert len(k.inputs)==1
n=k.inputs[0]
data['transition']={}
for a in ('global','core0','00','11','01'):
    for b in ('global','core0','00','11','01'):
        src,req={n:pick(n,a)},{n:pick(n,b)}
        v=asdict(m.estimate_transition(k,t,src,{},req))
        rr=m.evaluate_fixed_inputs(k,t,src,{},req)
        v['segment_ns']=min((r.latency_ns for r in rr if r.feasible),default=None)
        v['rejected']=[msg for r in rr for msg in r.diagnostics]
        data['transition'][a+'-'+b]=v
f.with_suffix('.fixed.json').write_text(json.dumps(data,indent=2))
