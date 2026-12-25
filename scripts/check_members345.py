from run_launch7 import *
import torch,sys
n=int(sys.argv[1])
torch.manual_seed(42)
root=Path('artifacts/wide345')
if len(sys.argv)>2:
    root=root/sys.argv[2]
    root.mkdir(exist_ok=True)
path=root/f'{n}.pt2'
e=torch.export.load('artifacts/'+('tilelang_projection_norm_projection' if n==3 else 'heads_one512/layer0')+'.pt2')
m=e.module(check_guards=False)
if n==3:
    m=torch.fx.GraphModule(m,m.graph)
    args=tuple(x.repeat(int(sys.argv[2]) if len(sys.argv)>2 else 4,1) for x in e.example_inputs[0])
else:
    nodes={v.name:v for v in m.graph.nodes}
    g=torch.fx.Graph()
    env={}
    args=[]
    for key in (['hidden'] if n==4 else ['cat_6','hidden']):
        v=nodes[key]
        env[v]=g.placeholder(key)
        x=v.meta['val']
        args.append(torch.randn(128,*x.shape[1:],dtype=x.dtype))
    def copy(v):
        if v not in env:
            if v.name=='reshape_4':v.args=(v.args[0],[128,-1])
            env[v]=g.node_copy(v,copy)
        return env[v]
    g.output(tuple(copy(nodes[k]) for k in (['einsum','einsum_1','einsum_2','mul_1'] if n==4 else ['add_42'])))
    m=torch.fx.GraphModule(m,g)
    args=tuple(args)
for key, w in list(m.named_buffers()) + list(m.named_parameters()):
    scale=(1,2,2) if w.ndim==3 else (2,)*w.ndim
    with torch.no_grad():
        w.set_(w.repeat(*scale))
args=tuple(x.repeat(*([1]*(x.ndim-1)+[2])) for x in args)
ep=torch.export.export(m,args,strict=False)
torch.testing.assert_close(ep.module()(*args),m(*args))
# use saved model
session = ArchlabOptimizationSession.from_request(parse_optimization_request(dict(
    schema_version=2,advanced=dict(input_shapes={str(k):list(x.shape) for k,x in zip(ep.graph_signature.user_inputs,args)}), source=str(path.resolve()), hardware='A4E', output_policy='retain')),
    source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
ops=session.source.program.operations
print([o.outputs[0] for o in ops],flush=True)
from archlab.application.card_stage_chain import ImportedCardStage
from archlab.application.card_stage_partition import partition_imported_card_stage
prog=session.source.program
ends={3:['matmul','to_8'],4:['mul_1','einsum','einsum_1'],5:['_unsafe_view','einsum','mul_1','matmul_6']}[n]
indices=[0]+[[o.outputs[0] for o in ops].index(v)+1 for v in ends]+[len(ops)]
groups=tuple(tuple(o.id for o in ops[a:b]) for a,b in zip(indices,indices[1:]))
part=partition_imported_card_stage(ImportedCardStage(prog,prog.external_tensor_ids),handoff_memory='dram',operation_groups=groups)
problem,domains,model=session._build_physical_partition(part,'segment')
last=model._segments[-1]
model._segments=(*model._segments[:-1],replace(last,root_values=tuple(v for v in last.root_values if v.tensor_id in problem.kernels[-1].inputs),result_values=problem.kernels[-1].outputs))
model=model.for_placement_domains(domains)
print(problem.graph_outputs,flush=True)
from tensor_placement_optimizer.model import thaw
steps=json.loads((root/f'{n}.json').read_text())['steps']
t=problem.tensors_by_id
inv={}
art={}
for i,(k,s) in enumerate(zip(problem.kernels,steps)):
    req={a:next(x for x in domains.placements_for(t[a]) if x.to_dict()==v) for a,v in s['requested'].items()}
    for a,b in req.items(): inv.setdefault(a,b)
    results=model.evaluate_fixed_inputs(k,t,inv,art,req)
    r=next(x for x in results if x.feasible and x.latency_ns==s['ns'] and {a:b.to_dict() for a,b in x.output_placements}==s['outputs'])
    metrics=thaw(r.metrics)['xpu_metrics']
    print(i,s['ns'],metrics['compute_mapping'].get('members'),metrics['compute_timing_complete'],flush=True)
    updates={**(dict(r.retained_input_placements) or req),**dict(r.output_placements)}
    changed={a for a,v in updates.items() if a in inv and inv[a]!=v}
    inv.update(updates)
    future={a for later in problem.kernels[i+1:] for a in later.inputs}|set(problem.graph_outputs)
    inv={a:b for a,b in inv.items() if a in future}
    art=model.update_artifacts(tensors=t,live_placements=inv,previous_artifacts=art,result_artifacts=dict(r.retained_artifacts),changed_placements=changed)
