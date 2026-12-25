"""Run each storage policy on the same auto partition."""
import sys,json,time
from pathlib import Path
from dataclasses import replace
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.request import parse_optimization_request
from tensor_placement_optimizer.physical_domain import FilteredPhysicalPlacementDomainProvider
from tensor_placement_optimizer.physical_dp import optimize_physical_placements

name=sys.argv[1]
source=Path('artifacts/arch_retry',name+'.pt2') if name in ('glm52_dense_ffn','deepseek_compressor_projection') else Path('examples/real_inputs')/Path('examples/real_inputs',name+'.yaml').read_text().split('source: ')[1].splitlines()[0]
s=ArchlabOptimizationSession.from_request(parse_optimization_request(dict(schema_version=2,source=str(source.resolve()),hardware='A4E',output_policy='retain')),source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
p,d,m=s.build_physical_segment_problem()
if name.startswith('tilelang'):
    a,b=m._segments
    op,=b.operations
    m._segments=(a,replace(b,root_values=tuple(v for v in b.root_values if v.tensor_id in op.inputs),result_values=op.outputs))
report=dict(source=str(source),cuts=s.recommended_cuts)
for mode in ['core0-rsram','global-dram','full']:
    domain=d if mode=='full' else FilteredPhysicalPlacementDomainProvider(d,(mode,))
    start=time.monotonic()
    try:
        r=optimize_physical_placements(p,domain,m.for_placement_domains(domain),initial_input_policy='preplaced',transition_preselection=True,mapping_baseline_pruning=True)
        report[mode]=dict(ns=r.total_latency_ns,steps=[dict(ns=x.latency_ns,inputs={k:v.to_dict() for k,v in x.selected_input_placements},outputs={k:v.to_dict() for k,v in x.output_placements}) for x in r.decisions])
    except ValueError as exc:
        report[mode]=dict(error=str(exc))
    report[mode]['seconds']=time.monotonic()-start
    Path('evidence/compare22',name+'.json').write_text(json.dumps(report,indent=2))
