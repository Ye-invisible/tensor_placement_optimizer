"""Export a separate BF16-only floating-point variant of full Layer 0."""
import json
from pathlib import Path
import torch

out = Path('artifacts/glm52_nocast')
out.mkdir(exist_ok=True)
extra = {'xroof.card.json': ''}
ep = torch.export.load('artifacts/glm52_full/layer0.pt2', extra_files=extra)
m = ep.module()
args, kwargs = ep.example_inputs
ref = m(*args, **kwargs)
m.bfloat16()
for n in list(m.graph.nodes):
    if n.target == torch.ops.aten._assert_tensor_metadata.default and n.kwargs.get("dtype") == torch.float32:
        n.kwargs = dict(n.kwargs, dtype=torch.bfloat16)
    if str(n.target).startswith(('aten.to.', 'aten._to_copy.')):
        assert n.args[0].meta['val'].is_floating_point() and n.meta['val'].is_floating_point()
        n.replace_all_uses_with(n.args[0])
        m.graph.erase_node(n)
m.graph.eliminate_dead_code()
m.recompile()
new = torch.export.export(m, args, kwargs, strict=False)
path = out / 'layer0.pt2'
torch.export.save(new, path, extra_files=extra)
loaded = torch.export.load(path)
for n in loaded.graph.nodes:
    assert not str(n.target).startswith(('aten.to.', 'aten._to_copy.', 'prims.convert_element_type'))
    v = n.meta.get('val')
    if isinstance(v, torch.Tensor) and v.is_floating_point():
        assert v.dtype == torch.bfloat16, (n, v.dtype)
actual = loaded.module()(*args, **kwargs)
errors = []
for a,b in zip(actual, ref, strict=True):
    assert a.shape == b.shape and torch.isfinite(a).all()
    errors.append(float((a.float()-b.float()).abs().max()))
report = dict(casts=0, sample_max_abs_errors=errors, nodes=sum(n.op=='call_function' for n in loaded.graph.nodes))
print(report)
(out/'validation.json').write_text(json.dumps(report, indent=2))
