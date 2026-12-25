"""Seek counterexamples to fusion coverage using successful split plans."""
from pathlib import Path
import json
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.model import Placement
from tensor_placement_optimizer.request import parse_optimization_request

def main():
    out=Path('artifacts/fusion_trial22')
    source=Path('artifacts/tilelang_projection_norm_projection.pt2').resolve()
    session=ArchlabOptimizationSession.from_request(parse_optimization_request(dict(
        schema_version=2,source=str(source),hardware='A4E',output_policy='retain')),
        source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
    steps=json.loads((out/'01.json').read_text())['steps']
    report=[]
    for i,cut in enumerate(['to_8','matmul']):
        p,d,m=session.build_physical_segment_problem(cuts=(cut,))
        k=p.kernels[i]
        def resolve(n,v):
            return next(x for x in d.placements_for(p.tensors_by_id[n]) if x.to_dict()==v)
        pair=steps[i:i+2]
        inputs={n:resolve(n,v) for s in pair for n,v in s['source'].items() if n in k.inputs}
        expected={n:resolve(n,v) for s in pair for n,v in s['outputs'].items() if n in k.outputs}
        assert set(inputs)==set(k.inputs) and set(expected)==set(k.outputs)
        results=list(m.for_placement_domains(d).evaluate_fixed_inputs(k,p.tensors_by_id,inputs,{},inputs))
        match=any(r.feasible and dict(r.output_placements)==expected for r in results)
        report.append(dict(edge=i,inputs=inputs,expected=expected,covered=match,
                           reasons=[r.diagnostics for r in results if not r.feasible]))
        print(i,match,report[-1]['reasons'][:1])
    (out/'guard.json').write_text(json.dumps(report,default=lambda v:v.to_dict(),indent=2))
if __name__=='__main__':
    main()
