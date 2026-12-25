import json
import sys
from pathlib import Path
from tensor_placement_optimizer.model import thaw
from run_layer0_once import ArchlabOptimizationSession, parse_optimization_request

root=Path('artifacts/heads_one512')
size=int(sys.argv[1])
out=Path('artifacts/scale_four')
out.mkdir(exist_ok=True)
path=out/f'{size}.pt2'
session=ArchlabOptimizationSession.from_request(parse_optimization_request(dict(schema_version=2,
    source=str(path.resolve()),hardware='A4E',output_policy='retain')),
    source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
from archlab.application.card_stage_chain import ImportedCardStage
from archlab.application.card_stage_partition import partition_imported_card_stage
program=session.source.program
ops=program.operations
assert len(ops)==21
# Keep the two downstream norms in a final, untimed group for liveness.
partition=partition_imported_card_stage(ImportedCardStage(program,program.external_tensor_ids),
    handoff_memory='dram',operation_groups=(tuple(o.id for o in ops[:6]),*((o.id,) for o in (ops[6],ops[13],ops[20]) ), tuple(o.id for o in ops[7:13]+ops[14:20])))
p,d,m=session._build_physical_partition(partition,'segment')
m=m.for_placement_domains(d)
from dataclasses import replace,asdict
from tensor_placement_optimizer.physical_dp import optimize_physical_placements
f=Path('artifacts/full13_exact')/str(size)
ks=p.kernels[:4]
used={x for k in ks for x in k.inputs+k.outputs}
p=replace(p,kernels=ks,tensors=tuple(x for x in p.tensors if x.id in used),
 graph_inputs=tuple(x for x in p.graph_inputs if x in used),
 graph_outputs=tuple(x for k in ks[1:] for x in k.outputs),
 initial_placements=tuple(x for x in p.initial_placements if x[0] in used))
audit={}
for t in p.tensors:
    raw=d.placements_for(t)
    assert len(set(raw)) == (7 if t.id=='b_lifted_tensor_0' else 13)
    supported=m.supported_placements_for(t,raw)
    audit[t.id]=[dict(v.to_dict(),supported=v in supported) for v in raw]
    print(t.id,len(raw),len(supported),flush=True)
f.with_suffix('.domains.json').write_text(json.dumps(audit,indent=2))
class Log(list):
    def append(self,row):
        super().append(row)
        print(row,flush=True)
stats=Log()
from math import prod
class FullDomain:
    def __getattr__(self,name):
        return getattr(m,name)

    def supported_placements_for(self,tensor,candidates):
        return candidates

    def preflight_inputs(self,kernel,tensors,selected):
        for v in selected.values():
            if thaw(v.attributes).get('mesh_placement')=='mesh_as_line':
                return 'mesh_as_line unsupported by XPU public contract'
        check=getattr(m,'preflight_inputs',None)
        return check(kernel,tensors,selected) if check else None

    def evaluate_fixed_inputs(self,*args,**kwargs):
        results=m.evaluate_fixed_inputs(*args,**kwargs)
        print(args[0].id,[(x.latency_ns if x.feasible else x.diagnostics) for x in results])
        return results

try:
    r=optimize_physical_placements(p,d,FullDomain(),initial_input_policy='preplaced',
        max_labels_per_stage=None,transition_preselection=False,mapping_baseline_pruning=False,
        inherit_only=False,layer_statistics=stats)
    result=asdict(r)
except ValueError as error:
    if not str(error).startswith('no feasible physical transition'):
        raise
    result={'error':str(error)}
assert stats
for i,s in enumerate(stats):
    assert not s['pruned'] and (s['completed'] or ('error' in result and not s['retained_states']))
    assert sorted(s['domain_sizes'])==([7,13] if i==0 else [13,13])
    assert s['input_combinations']==prod(s['domain_sizes'])*s['entry_states']
f.with_suffix('.json').write_text(json.dumps(dict(result=result,layers=stats),default=str,indent=2))
print('DONE',result.get('total_latency_ns',result.get('error')))
