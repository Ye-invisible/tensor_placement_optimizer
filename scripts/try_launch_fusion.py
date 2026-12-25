"""Test two transition boundaries and reject fusion on missing placement coverage."""
import json, sys
from tensor_placement_optimizer.launch_policy import candidates, choose
from dataclasses import replace
from pathlib import Path
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.physical_dp import optimize_physical_placements
from tensor_placement_optimizer.request import parse_optimization_request

def experiment():
    source = Path('artifacts/tilelang_projection_norm_projection.pt2').resolve()
    session = ArchlabOptimizationSession.from_request(parse_optimization_request(dict(
        schema_version=2, source=str(source), hardware='A4E', output_policy='retain')),
        source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
    p,d,m = session.build_physical_segment_problem(cuts=('matmul','to_8'))
    assert [len(s.operations) for s in m._segments] == [1,16,1]
    a,b,c = m._segments
    op, = c.operations
    assert set(c.result_values)-set(op.outputs)=={'to_2'}
    m._segments = (a,b,replace(c,root_values=tuple(v for v in c.root_values if v.tensor_id in op.inputs),result_values=op.outputs))
    out = Path('artifacts/fusion_trial22')
    out.mkdir(exist_ok=True)
    m=m.for_placement_domains(d)
    for mask in candidates(len(p.kernels), {}):
        from itertools import accumulate
        groups=tuple(accumulate(map(int,mask), initial=0))
        layers=[]
        try:
            r=optimize_physical_placements(p,d,m,kernel_groups=groups,initial_input_policy='preplaced',
                transition_preselection=True,mapping_baseline_pruning=True,layer_statistics=layers)
            steps=[dict(ns=x.latency_ns,source=dict(x.source_input_placements),
                        requested=dict(x.selected_input_placements),outputs=dict(x.output_placements))
                   for x in r.decisions]
            report=dict(ns=r.total_latency_ns,steps=steps)
        except ValueError as exc:
            report=dict(error=str(exc))
        report['queries']=sum(l['cost_queries'] for l in layers)
        (out/(mask+'.json')).write_text(json.dumps(report,default=lambda v:v.to_dict(),indent=2))
        print(mask,report.get('ns',report.get('error')),report['queries'],flush=True)

if __name__=='__main__':
    if "--replay" not in sys.argv:
        experiment()
    out = Path("artifacts/fusion_trial22")
    records = {mask: json.loads((out/(mask+".json")).read_text())
               for mask in candidates(3, {})}
    # A single successful probe cannot certify exhaustive layout coverage.
    summary = choose(records, {})
    (out/"selection.json").write_text(json.dumps(summary, indent=2))
    print(summary)
