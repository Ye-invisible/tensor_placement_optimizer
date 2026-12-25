import csv
import json
from pathlib import Path

root = Path('artifacts/combined')
rows = []
for path in sorted(root.glob('4_*/0.json')):
    name = path.parent.name
    data = json.loads(path.read_text())
    old = json.loads((Path('artifacts/supplement')/name/'0.json').read_text())
    assert data['groups'] == old['groups'] and data['baseline']=='combined'
    assert data['config']['max_labels_per_stage'] is None
    assert len(data['steps']) == 8 and sum(s['ns'] for s in data['steps']) == data['ns']
    bounds = data['baseline_costs_ns']
    assert data['incumbent_latency_ns']==min((v for v in bounds.values() if v is not None), default=None)
    row = dict(case=name, **bounds, bound_ns=data['incumbent_latency_ns'], old_ns=old['ns'],
               ns=data['ns'], identical_steps=data['steps']==old['steps'],
               old_s=round(old['seconds'],1), total_s=round(data['seconds'],1),
               old_queries=sum(x['cost_queries'] for x in old['layers']))
    total=0
    for phase,layers in {**data['baseline_layers'],'main':data['layers']}.items():
        row[phase+'_s']=round(sum(l['elapsed_seconds'] for l in layers),1)
        row[phase+'_queries']=sum(l['cost_queries'] for l in layers)
        total+=row[phase+'_queries']
    row['total_queries']=total
    row['saved_queries']=row['old_queries']-total
    row['main_bound_pruned']=sum(l['bound_pruned'] for l in data['layers'])
    row['main_transition_pruned']=sum(l['transition_pruned'] for l in data['layers'])
    rows.append(row)
    print(name,bounds,row['ns'],row['total_s'],total,row['saved_queries'])
if rows:
    with (root/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
