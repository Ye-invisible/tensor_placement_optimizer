import runpy,sys,json,time
from pathlib import Path
import tensor_placement_optimizer.backends.xpu.placed_block as pb
data=[]
def timed(original):
 def call(*a,**kw):
  start=time.perf_counter()
  result=original(*a,**kw)
  data.append((original.__name__,(time.perf_counter()-start)*1000))
  return result
 return call
for typ in list(vars(pb).values()):
 if isinstance(typ,type) and 'evaluate_fixed_inputs' in vars(typ) and 'estimate_transition' in vars(typ):
  for n in ['evaluate_fixed_inputs','estimate_transition']:setattr(typ,n,timed(getattr(typ,n)))
from tensor_placement_optimizer.cli import main
for i in ['off','on','on','off']:
 root='artifacts/eval26/perf_'+i
 data.clear()
 pre='--' if i=='on' else '--no-'
 t=time.perf_counter()
 main(['artifacts/arch_getitem/mla.yaml','--no-kernel-cuts','--archlab-root',str(Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2'),'--placement-set','full','--initial-input-policy','preplaced','--output-policy','retain','--incumbent-beam-width','0',pre+'transition-preselection',pre+'mapping-baseline-pruning','--output',root+'.json'])
 print(json.dumps([i,time.perf_counter()-t,data]),flush=True)
