"""Compare physical DP and explicit custody-aware factors on Mimic chains."""
from math import inf
from pathlib import Path
import json
from run_mimic_evidence import _chain_problem, MimicPlacedBlockCostModel, optimize_physical_placements
from tensor_placement_optimizer.branch_dp import eliminate


def check(n, seed):
    p, d, values = _chain_problem(n, 3)
    def model():
        return MimicPlacedBlockCostModel(values, seed=seed, transition_scale_ns=100)
    row = dict(kernels=n, tensors=n+1, seed=seed)
    for name, pre, mapping in [('exact',False,False), ('pre',True,False), ('all',True,True)]:
        result = optimize_physical_placements(p,d,model(),initial_input_policy='preplaced',
            transition_preselection=pre,mapping_baseline_pruning=mapping)
        row[name] = result.total_latency_ns
        row[name+'_queries'] = result.stats.cost_queries
    backend = model()
    domains, factors, paths = {}, [], []
    prev = [None]
    for i,k in enumerate(p.kernels):
        x,y = k.inputs[0], k.outputs[0]
        ids, costs, choices = {}, {}, {}
        for j,source in enumerate(prev):
            for req in values[x]:
                loc,handle = source or (req,None)
                for r in backend.evaluate_fixed_inputs(k,p.tensors_by_id,{x:loc},{x:handle},{x:req}):
                    if not r.feasible:
                        continue
                    state = dict(r.output_placements)[y],dict(r.retained_artifacts)[y]
                    label = ids.setdefault(state,len(ids))
                    key = (j,label) if i else (label,)
                    if r.latency_ns < costs.get(key,inf):
                        costs[key] = r.latency_ns
                        choices[key] = req,state
        prev = list(ids)
        domains[i] = range(len(ids))
        scope = (i-1,i) if i else (i,)
        factors.append((scope,lambda *key,c=costs:c.get(key,inf)))
        paths.append((scope,choices))
    sol = eliminate(domains,factors)
    replay = model()
    total,source = 0,None
    for k,(scope,choices) in zip(p.kernels,paths):
        x,y = k.inputs[0],k.outputs[0]
        req,target = choices[tuple(sol['plan'][i] for i in scope)]
        loc,handle = source or (req,None)
        options = replay.evaluate_fixed_inputs(k,p.tensors_by_id,{x:loc},{x:handle},{x:req})
        total += min(r.latency_ns for r in options if r.feasible and
                     (dict(r.output_placements)[y],dict(r.retained_artifacts)[y])==target)
        source = target
    row.update(table=sol['cost'],replay=total)
    assert row['exact']==row['pre']==row['table']==total, row
    return row


if __name__=='__main__':
    rows=[check(n,s) for n in (18,50,100) for s in range(5)]
    Path('artifacts/supplement/mimic_chain.json').write_text(json.dumps(rows,indent=2))
