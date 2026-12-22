import sys, time, json, statistics
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'projects/tilelang-samples/samples/glm_5_2'))
from transformer_block.support.config import MODEL_CONFIG as cfg
from transformer_block.support.fixtures import make_hidden, make_block_weights
from transformer_block.support.static_cache import StaticCacheMetadata
from transformer_block.support.block_reference import block_stage_reference

torch.set_num_threads(4)
step=StaticCacheMetadata(cfg.batch_size,cfg.cache_capacity).prepare((32,0,0,0))
w=make_block_weights(0,seed=2026,config=cfg)
x=make_hidden(32,seed=0,config=cfg)
times=[]
with torch.inference_mode():
    for i in range(6):
        t=time.perf_counter()
        y=block_stage_reference(x,w,step,layer_index=0,config=cfg)
        times.append((time.perf_counter()-t)*1000)
        outputs=(y.output,y.latent_cache,y.index_cache,y.indices)
        if i==0:
            ref=tuple(v.clone() for v in outputs)
        for a,b in zip(outputs,ref):
            assert torch.isfinite(a).all()
            torch.testing.assert_close(a,b,atol=0,rtol=0)
print(json.dumps(dict(cpu_ms=times[1:],median_ms=statistics.median(times[1:]),shapes=[list(v.shape) for v in outputs],synthetic_weights=True)))
