import torch,sys,json,time,traceback
from pathlib import Path
from dataclasses import replace,asdict
import export_real_blocks_pt2 as e
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.request import parse_optimization_request
from tensor_placement_optimizer.model import thaw
from probe_ffn_allcores import active
o=Path('artifacts/eval26')
class Op(torch.nn.Module):
 def forward(self,x,w):
  if kind=='mm':return x@w
  if kind=='bmm':return torch.bmm(x,w)
  if kind=='fuse':return torch.relu(x@w)
  if kind=='norm':return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)
  return {'add':lambda:x+w,'mul':lambda:x*w,'cast':lambda:x.float(),'reduce':lambda:x.mean(-1,keepdim=True),'softmax':lambda:x.softmax(-1),'transpose':lambda:x.t(),'reshape':lambda:x.reshape(2,-1),'slice':lambda:x[:,:64],'relu':lambda:x.relu()}[kind]()
def run():
 batch=(2,) if kind=='bmm' else ()
 args=(torch.ones(*batch,M,K,dtype=torch.bfloat16),torch.ones(*batch,*((K,N) if kind in ['mm','bmm','fuse'] else (M,K)),dtype=torch.bfloat16))
 case=replace(e.CASES[0],factory=Op,name=f'{kind}_{M}_{K}_{N}',inputs=lambda:args,input_axes={'x':('batch', 'm','k')[-args[0].ndim:],'w':('batch','k','n')[-args[1].ndim:]},outputs=(('y',tuple(Op()(*args).shape)),),logical_kernels=(kind,))
 path=e.export_case(case,o)
 req=parse_optimization_request(dict(schema_version=2,source=str(path.resolve()),hardware='A4E',output_policy='retain'))
 s=ArchlabOptimizationSession.from_request(req,source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
 p,d,m=s.build_physical_segment_problem(cuts=())
 k,=p.kernels
 t=p.tensors_by_id
 def pick(n,code):
  axes=[x for x,_ in t[n].shape][-2:]
  for x in m.supported_placements_for(t[n],d.placements_for(t[n])):
   a=thaw(x.attributes)
   if code=='C':
    if a['owner']=='core0':return x
   elif a['owner']=='all_cores' and a['axis_bindings']=={key:axes[int(v)] for key,v in zip(('row','col'),code) if v!='R'}:return x
  raise ValueError('domain excludes '+code)
 for key,codes in {'C':['C','C'],'R':['RR','RR'],'M':['00','RR'],'N':['RR','11'],'MN':['0R','R1'],'K':['01','01']}.items():
  mat=kind in ['mm','fuse','bmm']
  if not mat and key=='K':continue
  if not mat: codes=[dict(C='C',R='RR',M='00',N='11',MN='01')[key]]*2
  row=dict(shape=[M,K,N],op=kind,policy=key,inputs=k.inputs)
  try:
   a={n:pick(n,codes[int(n=='w')]) for n in k.inputs}
   for rep in range(2 if M==512 and K==128 else 1):
    st=time.perf_counter()
    r=m.evaluate_fixed_inputs(k,t,a,{},a)
    elapsed=time.perf_counter()-st
    v=min((x for x in r if x.feasible),key=lambda x:x.latency_ns,default=None)
    row.update(rep=rep,ms=elapsed*1000)
    if v:
     z=thaw(v.metrics)['xpu_metrics']
     row.update(ns=v.latency_ns,complete=z['compute_timing_complete'],method=z['selected_method'],active=active(z),read=z['read_bytes'],write=z['write_bytes'],mapping=z['compute_mapping'],gaps=z['timing_gaps'],candidates=[(c.get('latency_ns'),c.get('compute_timing_complete')) for c in z['candidates'] if c.get('status')=='success'])
    else:row.update(error=[msg for x in r for msg in x.diagnostics])
    print(json.dumps(row),flush=True)
  except Exception as ex: print(json.dumps(dict(row,error=str(ex))),flush=True)
for item in sys.argv[1:]:
 kind,mm,kk,nn=item.split(',')
 M,K,N=map(int,(mm,kk,nn))
 try:run()
 except Exception as ex:print(json.dumps(dict(op=kind,shape=[M,K,N],failure=str(ex))),flush=True)
