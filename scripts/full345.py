from run_launch7 import *
from layer0_boundaries import separate_launches
import sys
n=int(sys.argv[1])
name='tilelang_projection_norm_projection'
cuts,sizes=LAYOUTS[name]
cfg=Path('examples/real_inputs',name+'.yaml')
path=cfg.parent/yaml.safe_load(cfg.read_text())['source'] if n==3 else Path('artifacts/heads_one512/layer0.pt2')
session = ArchlabOptimizationSession.from_request(parse_optimization_request(dict(
    schema_version=2, source=str(path.resolve()), hardware='A4E', output_policy='retain')),
    source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
if n==3:
    problem, domains, model = session.build_physical_segment_problem(cuts=cuts)
    if [len(s.operations) for s in model._segments] != sizes:
        raise ValueError(f'{name}: check PT2 launch boundaries')
    if name.startswith('tilelang'):
        a,b,c = model._segments
        op, = c.operations
        assert set(c.result_values)-set(op.outputs)=={'to_2'}
        model._segments = (a,b,replace(c,root_values=tuple(v for v in c.root_values
                                    if v.tensor_id in op.inputs),result_values=op.outputs))
else:
    labels,(p,domains,model)=separate_launches(session)
    ks=p.kernels[:4] if n==4 else p.kernels[-5:]
    ins={v for k in ks for v in k.inputs}
    outs={v for k in ks for v in k.outputs}
    external=set(p.graph_outputs)|{v for k in p.kernels if k not in ks for v in k.inputs}
    problem=replace(p,kernels=ks,graph_inputs=tuple(sorted(ins-outs)),graph_outputs=tuple(sorted(outs&external)),initial_placements=tuple((v,dict(p.initial_placements).get(v,p.initial_placements[0][1])) for v in sorted(ins-outs)),required_output_placements=(),tensors=tuple(t for t in p.tensors if t.id in ins|outs))
if n==5:
    last=model._segments[-1]
    assert set(last.operations[-1].inputs)<=set(ks[-1].inputs)
    model._segments=(*model._segments[:-1],replace(last,root_values=tuple(v for v in last.root_values if v.tensor_id in ks[-1].inputs),result_values=ks[-1].outputs))
model=model.for_placement_domains(domains)
print(problem.graph_outputs,flush=True)
class Log(list):
    def append(self,x):
        print(x,flush=True)
        super().append(x)
r=optimize_once(problem,domains,model,kernel_groups=tuple(range(n)),layers=Log(),pruning="transition",cost_cache_size=4096)
Path(f'artifacts/full345/{n}.json').write_text(json.dumps(r,default=lambda x:x.to_dict(),indent=2))
