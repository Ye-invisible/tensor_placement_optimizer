from run_launch7 import *
import torch,sys
n=int(sys.argv[1])
torch.manual_seed(42)
T,S=map(int,sys.argv[2:])
root=Path(f'artifacts/unbounded345/{"qb" if n==5 else n}_{T}_{S}')
root.mkdir(exist_ok=True)
path=root/f'{n}.pt2'
e=torch.export.load('artifacts/'+('tilelang_projection_norm_projection' if n==3 else 'heads_one512/layer0')+'.pt2')
m=e.module(check_guards=False)
if n==3:
    m=torch.fx.GraphModule(m,m.graph)
    args=tuple(x.repeat(4,1)[:T] for x in e.example_inputs[0])
else:
    nodes={v.name:v for v in m.graph.nodes}
    g=torch.fx.Graph()
    env={}
    args=[]
    for key in (["hidden"] if n==5 else ["reshape_4","hidden"]):
        v=nodes[key]
        env[v]=g.placeholder(key)
        x=v.meta['val']
        args.append(torch.randn(T,*x.shape[1:],dtype=x.dtype))
    def copy(v):
        if v not in env:
            if v.name=="reshape_1":v.args=(v.args[0],[T,4,64*S])
            env[v]=g.node_copy(v,copy)
        return env[v]
    g.output(tuple(copy(nodes[k]) for k in (["reshape_1","einsum_1"] if n==5 else ["add_42"])))
    m=torch.fx.GraphModule(m,g)
    args=tuple(args)
for key, w in list(m.named_buffers()) + list(m.named_parameters()):
    scale=(1,2,2) if w.ndim==3 else (S,)*w.ndim
    with torch.no_grad():
        w.set_(w.repeat(*scale))
args=tuple(x.repeat(*([1]*(x.ndim-1)+[S])) for x in args)
ep=torch.export.export(m,args,strict=False)
torch.testing.assert_close(ep.module()(*args),m(*args))
torch.export.save(ep,path)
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
    part=partition_imported_card_stage(ImportedCardStage(prog,prog.external_tensor_ids),handoff_memory='dram',operation_groups=groups)
    p,d,m=session._build_physical_partition(part,'segment')
    last=m._segments[-1]
    m._segments=(*m._segments[:-1],replace(last,root_values=tuple(v for v in last.root_values if v.tensor_id in p.kernels[-1].inputs),result_values=p.kernels[-1].outputs))
    m=m.for_placement_domains(d)
    layers=[]
    try:
        r=optimize_physical_placements(p,d,m,initial_input_policy='preplaced',transition_preselection=True,mapping_baseline_pruning=True,max_labels_per_stage=None,layer_statistics=layers,cost_cache_size=4096)
    finally:
        (root/f'{len(groups)}.layers').write_text(json.dumps(layers))
    return r,None,m
import time
start=time.monotonic()
r,_,m,info=best_contraction_partition(segs,SemanticKind.CONTRACTION,solve)
info.update(search_s=time.monotonic()-start,beam_width=None)
info['ns']=r.total_latency_ns
info['steps']=[dict(ns=s.latency_ns,outputs=dict(s.output_placements),inputs=dict(s.selected_input_placements)) for s in r.decisions]
(root/'result.json').write_text(json.dumps(info,default=lambda x:x.to_dict(),indent=2))
