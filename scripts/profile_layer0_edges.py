"""Count input combinations, provider requests and ArchLab evaluate calls."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import json
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.request import parse_optimization_request
from tensor_placement_optimizer.physical_dp import optimize_physical_placements
from layer0_boundaries import partition_groups,select

def profile(source, layer):
    s=ArchlabOptimizationSession.from_request(parse_optimization_request(dict(
        schema_version=2, source=str(source.resolve()), hardware='A4E', output_policy='retain')),
        source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
    if layer:
        select(s,source)
        _, (p,d,m)=partition_groups(s)
    else:
        p,d,m=s.build_physical_segment_problem(cuts=())
    m=m.for_placement_domains(d)
    domains=[{n:len(m.supported_placements_for(p.tensors_by_id[n],d.placements_for(p.tensors_by_id[n])))
              for n in k.inputs} for k in p.kernels]
    report={'domains':domains}
    cls=type(m._session(0))
    original=cls.evaluate
    for mode in (['connect','cut'] if layer else ['single']):
        calls=Counter()
        reasons=Counter()
        layers=[]
        def evaluate(obj,*args,**kw):
            calls['backend']+=1
            return original(obj,*args,**kw)
        provider=m.evaluate_fixed_inputs
        def observe(*args,**kw):
            results=provider(*args,**kw)
            calls['requests']+=1
            if any(r.feasible for r in results):
                calls['feasible_requests']+=1
            else:
                reasons.update(str(r.diagnostics)[:160] for r in results)
            return results
        with patch.object(cls,'evaluate',evaluate),patch.object(m,'evaluate_fixed_inputs',observe):
            try:
                r=optimize_physical_placements(p,d,m,kernel_groups=(0,)*len(p.kernels) if mode=='connect' else None,
                    initial_input_policy='preplaced',transition_preselection=True,mapping_baseline_pruning=True,layer_statistics=layers)
                status=r.total_latency_ns
            except ValueError as exc:
                status=str(exc)
        report[mode]=dict(status=status,calls=calls,layers=layers,reasons=reasons)
        print(mode,status,calls,flush=True)
    Path('artifacts',source.stem+'_request_profile.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    profile(Path('artifacts/glm52_nocast/layer0.pt2'),True)
    profile(Path('examples/pt2_real_blocks/minimax_dense_ffn.pt2'),False)
