import sys,time,json,torch
from pathlib import Path
from run_launch7 import ArchlabOptimizationSession,parse_optimization_request,replace,optimize_physical_placements
import argparse
from tensor_placement_optimizer.physical_dp import optimize_with_beam_incumbent
parser=argparse.ArgumentParser()
parser.add_argument('case')
parser.add_argument('mode')
parser.add_argument('--baseline', choices=['combined','off'], default='combined')
args=parser.parse_args()
case,mode,baseline=args.case,args.mode,args.baseline
if mode=='mapping': mode='fixed'
n={'3':3,'4':4,'qb':5}[case.split('_')[0]]
root=Path('artifacts/supplement' if baseline=='off' else 'artifacts/combined')/(case+'_'+mode)
root.mkdir(parents=True,exist_ok=True)
path=Path('artifacts/auto345')/case/f'{n}.pt2'
ep=torch.export.load(path)
args=ep.example_inputs[0]
session = ArchlabOptimizationSession.from_request(parse_optimization_request(dict(
    schema_version=2,advanced=dict(input_shapes={str(k):list(x.shape) for k,x in zip(ep.graph_signature.user_inputs,args)}), source=str(path.resolve()), hardware='A4E', output_policy='retain')),
    source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
ops=session.source.program.operations
print([o.outputs[0] for o in ops],flush=True)
from archlab.application.card_stage_chain import ImportedCardStage
from archlab.application.card_stage_partition import partition_imported_card_stage
from tensor_placement_optimizer.partition_search import best_contraction_partition
from archlab.ir.semantic import SemanticKind
from types import SimpleNamespace
prog=session.source.program
sizes={3:[1,16,1],4:[1,7,6,1],5:[6,1,6,2,1]}[n]
assert sum(sizes)==len(ops),len(ops)
segs=[SimpleNamespace(operations=ops[sum(sizes[:i]):sum(sizes[:i+1])]) for i in range(n)]
def solve(groups):
    idx=len(trials)
    row=dict(groups=groups)
    trials.append(row)
    start=time.monotonic()
    part=partition_imported_card_stage(ImportedCardStage(prog,prog.external_tensor_ids),handoff_memory='dram',operation_groups=groups)
    p,d,m=session._build_physical_partition(part,'segment')
    last=m._segments[-1]
    m._segments=(*m._segments[:-1],replace(last,root_values=tuple(v for v in last.root_values if v.tensor_id in p.kernels[-1].inputs),result_values=p.kernels[-1].outputs))
    m=m.for_placement_domains(d)
    layers=[]
    config=dict(initial_input_policy='preplaced',transition_preselection=mode!='plain',mapping_baseline_pruning=mode not in ('plain','transition'),max_labels_per_stage=None,cost_cache_size=4096,inherit_only=mode=='inherit')
    if mode in ('semantic','semantic_checked'):
        config['semantic_kinds']=m.inheritance_kinds(p.kernels)
    if mode=='group':
        config['kernel_groups']=tuple(next(i for i,s in enumerate(segs) if any(o.id==g[0] for o in s.operations)) for g in groups)
    row.update(config=config,layers=layers)
    try:
        incumbent=None
        row['baseline']=baseline
        if baseline=='combined':
            assert config['max_labels_per_stage'] is None
            opts={k:v for k,v in config.items() if k!='max_labels_per_stage'}
            row['baseline_layers']={}
            incumbent=optimize_with_beam_incumbent(p,d,m,layer_statistics=layers,baseline_layers=row['baseline_layers'],**opts)
            row['baseline_costs_ns']=incumbent.baseline_costs
            row['incumbent_latency_ns']=incumbent.baseline.total_latency_ns if incumbent.baseline else None
            r=incumbent.result
        else:
            r=optimize_physical_placements(p,d,m,layer_statistics=layers,**config)
        row.update(ns=r.total_latency_ns,steps=[dict(ns=s.latency_ns,outputs=dict(s.output_placements),inputs=dict(s.selected_input_placements)) for s in r.decisions])
        return r,incumbent,m
    except Exception as exc:
        row['error']=repr(exc)
        raise
    finally:
        row['seconds']=time.monotonic()-start
        (root/f'{idx}.json').write_text(json.dumps(row,default=lambda x:x.to_dict(),indent=2))
trials=[]
if mode=='auto':
    r,_,m,info=best_contraction_partition(segs,SemanticKind.CONTRACTION,solve)
    info.update(ns=r.total_latency_ns,seconds=sum(t['seconds'] for t in trials))
    (root/'result.json').write_text(json.dumps(info,indent=2))
else:
    solve(tuple(map(tuple,json.loads((path.parent/'result.json').read_text())['operation_groups'])))
