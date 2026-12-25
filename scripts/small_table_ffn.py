"""Run the archived FFN partition at T=16 H=128."""
import torch, json, runpy,sys
from pathlib import Path
root=Path('artifacts/auto345/4_32_1')
out=root.parent/'ffn16x128'
out.mkdir(exist_ok=True)
ep=torch.export.load(root/'4.pt2')
mod=ep.module(check_guards=False)
mod=torch.fx.GraphModule(mod,mod.graph)
for k,w in mod.named_buffers():
    w.set_(w[tuple(slice(0,d//4) for d in w.shape)].clone())
args=tuple(x[:16,:x.shape[1]//4].contiguous() for x in ep.example_inputs[0])
new=torch.export.export(mod,args,strict=False)
torch.testing.assert_close(new.module()(*args),mod(*args))
torch.export.save(new,out/'4.pt2')
(out/'result.json').write_text(json.dumps(dict(ns=None,operation_groups=json.loads((root/'result.json').read_text())['operation_groups'])))
sys.argv=['table345.py',out.name]
runpy.run_path('scripts/table345.py',run_name='__main__')
