"""Audit the nine fixed-partition searches, keeping requests and states separate."""
from pathlib import Path
import csv
import json
from collections import Counter

root = Path('artifacts/supplement')
rows = []
for path in sorted(root.glob('*_fixed/0.json')):
    data = json.loads(path.read_text())
    case = path.parent.name.removesuffix('_fixed')
    assert data['config']['max_labels_per_stage'] is None
    c = Counter()
    for layer in data['layers']:
        c.update({k:v for k,v in layer.items() if type(v) is int})
    c['candidate_bound'] = c['bound_pruned'] - c['request_bound_pruned']
    c['requests'] = c['input_combinations'] + c['request_bound_pruned']
    assert c['input_combinations'] == sum(c[k] for k in (
        'memory_preflight_pruned','contract_preflight_pruned','transition_infeasible',
        'transition_pruned','mapping_identity_infeasible_pruned','mapping_baseline_pruned',
        'cache_hits','cost_queries')),case
    assert c['feasible'] == c['candidate_bound'] + c['merged'] + c['retained_states'],case
    for mode in ('group','plain','transition'):
        other=json.loads((root/f'{case}_{mode}/0.json').read_text())
        assert other['groups']==data['groups']
        c[mode+'_run_queries']=sum(x['cost_queries'] for x in other['layers'])
    c.pop('complete_path_upper_bound_ns',None)
    rows.append(dict(case=case,**c))
assert len(rows)==9
with (root/'pruning_counts.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
for key in ('requests','cost_queries','plain_run_queries','transition_run_queries','group_run_queries','mapping_identity_infeasible_pruned','mapping_baseline_pruned','merged','retained_states'):
    print(key,sum(x[key] for x in rows))
