import torch, json
from pathlib import Path

out=Path('artifacts/heads512')
out.mkdir(exist_ok=True)
extra={'xroof.card.json':''}
ep=torch.export.load('artifacts/small512_bf16/layer0.pt2',extra_files=extra)
m=ep.module()
args,kw=ep.example_inputs
xs=[args[0],torch.zeros_like(args[0]),torch.randn(args[0].shape,generator=torch.Generator().manual_seed(9)).bfloat16()]
refs=[m(x) for x in xs]
def heads(a,b):
    return torch.cat([(a[i]@b[i]).unsqueeze(0) for i in range(4)],0)
for n in m.graph.nodes:
    if n.target==torch.ops.aten.bmm.default:
        assert n.args[0].meta['val'].shape[0]==4
        n.target=heads
m.recompile()
new=torch.export.export(m,args,kw,strict=False)
path=out/'layer0.pt2'
torch.export.save(new,path,extra_files=extra)
fn=torch.export.load(path).module()
for x,y in zip(xs,refs):
    torch.testing.assert_close(fn(x),y,atol=0,rtol=0)
print('exact',flush=True)
