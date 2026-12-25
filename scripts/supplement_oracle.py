import sys, time, random, json
from pathlib import Path
from itertools import product
sys.path.insert(0,'tests')
import test_dag_oracle as toy
from tensor_placement_optimizer.branch_dp import eliminate
from tensor_placement_optimizer.model import Placement
def run(deps,count,seed,oracle):
    rng=random.Random(seed)
    toy.P=tuple(Placement('toy',str(j)) for j in range(count))
    toy.MOVE=tuple(tuple(0 if i==j else 10 for i in range(count)) for j in range(count))
    nodes=''.join(chr(256+i) for i in range(len(deps)))
    dep={y:''.join(nodes[j] for j in inputs) or 'X' for y,inputs in zip(nodes,deps)}
    costs={y:[rng.randrange(1,31) for j in range(count)] for y in nodes}
    p=toy.parse_problem(dict(schema_version=1,graph_inputs=['X'],graph_outputs=[nodes[-1]],
        initial_placements={'X':toy.P[0].to_dict()},tensors=[dict(id=y,shape={'M':1},dtype='bf16') for y in 'X'+nodes],
        kernels=[dict(id=y,operation='toy',inputs=list(dep[y]),outputs=[y]) for y in nodes]))
    model=toy.Toy(costs,len(nodes)+1)
    row=dict(n=len(nodes),count=count,seed=seed)
    def score(plan):
        return sum(costs[y][plan[y]]+sum(10 for x in dep[y] if x!='X' and plan[x]!=plan[y]) for y in nodes)
    if oracle:
        row['oracle']=min(score(dict(zip(nodes,vs))) for vs in product(range(count),repeat=len(nodes)))
    for mode in ['exact','transition','all']:
        start=time.perf_counter()
        r=toy.optimize_physical_placements(p,model,model,initial_input_policy='preplaced',transition_preselection=mode!='exact',mapping_baseline_pruning=mode=='all')
        row[mode+'_s']=time.perf_counter()-start
        row[mode]=r.total_latency_ns
        row[mode+'_queries']=r.stats.cost_queries
        assert score({s.kernel_id:toy.P.index(dict(s.output_placements)[s.kernel_id]) for s in r.decisions})==row[mode]
    start=time.perf_counter()
    factors=[((y,),lambda i,y=y:costs[y][i]) for y in nodes]+[((x,y),lambda i,j:10*(i!=j)) for y in nodes for x in dep[y] if x!='X']
    r=eliminate(dict.fromkeys(nodes,range(count)),factors)
    row['table_s']=time.perf_counter()-start
    row['table']=r['cost']
    assert score(r['plan'])==row['exact']==row['table']==row.get('oracle',row['table']),row
    return row
with open('artifacts/supplement/oracle.jsonl','w') as f:
    for name,inputs in toy.GRAPHS.items():
        for seed in range(100):
            row=run([[ord(x)-65 for x in dep if x!='X'] for dep in inputs],3,seed,True)
            print(json.dumps(dict(row,graph=name)),file=f,flush=True)
    for n,c in [(n,3) for n in (3,5,10,20,50,100)]+[(10,c) for c in (2,4,8,16)]:
        for name in ('chain','skip'):
            row=run([[] if not i else [i-1,i-2] if name=='skip' and i%3==2 else [i-1] for i in range(n)],c,42,False)
            print(json.dumps(dict(row,graph=name)),file=f,flush=True)
