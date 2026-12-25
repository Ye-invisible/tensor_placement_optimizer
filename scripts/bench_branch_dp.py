"""Layer 0 topology, synthetic local costs. No ArchLab timing claims."""
import json
from pathlib import Path
from random import Random
from math import inf
from tensor_placement_optimizer.branch_dp import eliminate

data = json.loads(Path("artifacts/heads_one512/profile_grouped_local_cached.json").read_text())
steps = data["steps"]
nodes = data["groups"]
producer = {t:n for n,s in zip(nodes,steps) for t in s["outputs"]}
parents = [tuple(dict.fromkeys(producer[t] for t in s["source"] if t in producer)) for s in steps]
domains = dict.fromkeys(nodes,range(3))
rng = Random(42)
base = []
for n,inputs in zip(nodes,parents):
    costs = [rng.randint(1,50) for _ in range(3)]
    base.append((inputs+(n,), lambda *p,c=costs:c[p[-1]]+sum(10 for v in p[:-1] if v!=p[-1])))
report = {}
for cap in (None,3):
    factors = base.copy()
    # One bundle per producer. Keep final caches, indices and block output live.
    if cap:
        for i in range(1,len(nodes)+1):
            live = set(nodes[:i]) & set().union({'latent_store','cache_store','score_topk','add'},*parents[i:])
            if len(live)>cap:
                factors.append((sorted(live),lambda *v:inf if v.count(0)>cap else 0))
    runs = dict(ordered=eliminate(domains,factors,order=sorted(nodes,key=lambda n:len(nodes) if n in {"latent_store","cache_store","score_topk","add"} else max([nodes.index(n)]+[i for i,p in enumerate(parents) if n in p]))),
                branch=eliminate(domains,factors))
    assert runs['ordered']['cost']==runs['branch']['cost']
    for r in runs.values():
        assert sum(f(*(r['plan'][n] for n in scope)) for scope,f in factors)==r['cost']
        print(cap,r['cost'],r['combinations'],r['peak_message_rows'])
    report[str(cap)]=runs
Path('evidence/branch_dp.json').write_text(json.dumps(report,indent=2))
