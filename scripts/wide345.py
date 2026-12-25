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
torch.export.save(ep,path)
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
class Log(list):
    def append(self,x):
        print(x,flush=True)
        super().append(x)
r=optimize_once(problem,domains,model,kernel_groups=tuple(range(n)),layers=Log(),pruning="transition",cost_cache_size=4096)
(root/f'{n}.json').write_text(json.dumps(r,default=lambda x:x.to_dict(),indent=2))
