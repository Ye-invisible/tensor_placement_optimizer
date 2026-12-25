"""Synthetic, same Layer 0 topology and capacity units as bench_branch_dp."""
import json
from pathlib import Path
from random import Random
from math import inf
from tensor_placement_optimizer.branch_dp import eliminate, serial_replay

data = json.loads(Path("artifacts/heads_one512/profile_grouped_local_cached.json").read_text())
nodes = data["groups"]
producer = {t:n for n,s in zip(nodes,data["steps"]) for t in s["outputs"]}
parents = [tuple(dict.fromkeys(producer[t] for t in s["source"] if t in producer))
           for s in data["steps"]]
domains = dict.fromkeys(nodes,range(3))
checks = []
for i in range(1,len(nodes)+1):
    live = set(nodes[:i]) & set().union({'latent_store','cache_store','score_topk','add'},*parents[i:])
    if len(live)>3:
        checks.append((sorted(live), lambda *v:v.count(0)<=3))
rows=[]
for seed in range(100):
    rng=Random(seed)
    base=[]
    for n,inputs in zip(nodes,parents):
        costs=[rng.randint(1,50) for _ in range(3)]
        base.append((inputs+(n,),lambda *p,c=costs:c[p[-1]]+sum(10 for v in p[:-1] if v!=p[-1])))
    eager=eliminate(domains,base+[(s,lambda *v,f=f:0 if f(*v) else inf) for s,f in checks])
    lazy=serial_replay(domains,base,checks)
    assert eager['cost']==lazy['cost']
    assert sum(f(*(lazy['plan'][n] for n in s)) for s,f in base)==lazy['cost']
    rows.append(dict(seed=seed,eager=eager['combinations'],lazy=lazy))
Path('evidence/serial_replay.json').write_text(json.dumps(rows,indent=2))
print(sum(len(r['lazy']['rounds'])>1 for r in rows),sum(r['eager'] for r in rows),
      sum(r['lazy']['total_combinations'] for r in rows),max(len(r['lazy']['rounds']) for r in rows))
print(rows[42]['lazy']['rounds'])
