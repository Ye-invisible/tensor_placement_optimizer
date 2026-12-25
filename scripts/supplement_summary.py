from pathlib import Path
import json,csv
from itertools import combinations
root=Path('artifacts/supplement')
def read(p):
    return json.loads(p.read_text())
def write(name,rows):
    if not rows:return
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=dict.fromkeys(k for r in rows for k in r))
        w.writeheader()
        w.writerows(rows)
rows=[]
for path in sorted(root.glob('*/[0-9]*.json')):
    r=read(path)
    assert r['config']['max_labels_per_stage'] is None and r['config']['initial_input_policy']=='preplaced'
    if 'ns' in r:assert r['ns']==sum(s['ns'] for s in r['steps'])
    rows.append(dict(run=path.parent.name,trial=path.stem,segments=len(r['groups']),ns=r.get('ns'),seconds=r['seconds'],queries=sum(l['cost_queries'] for l in r['layers']),error=r.get('error','')[:130]))
write('trials.csv',rows)
cases=[]
for path in sorted(root.glob('*_baseline.json')):
    case=path.stem[:-9]
    row=dict(case=case)
    for policy,r in read(path).items():row[policy]=r.get('ns',f"failed_at_{r.get('failed_at')}")
    if case!='18':
        table=read(Path('artifacts/table345')/(case+'.json'))
        row.update(table_ns=table['replay_ns'],table_seconds=table['build_s']+table['solve_s']+table['replay_s'])
        for mode in ('fixed','group','inherit','transition','plain'):
            p=root/(case+'_'+mode)/'0.json'
            if p.exists():row[mode]=read(p).get('ns','failed')
        p=root/(case+'_auto')/'result.json'
        if p.exists():
            r=read(p)
            row.update(auto_ns=r['ns'],auto_seconds=r['seconds'],same_partition=r['operation_groups']==read(Path('artifacts/auto345')/case/'result.json')['operation_groups'])
    cases.append(row)
write('comparison.csv',cases)
data=read(Path('artifacts/xpu_gem5_capability_sweep/gem5_results.json'))['results']
valid=[x for x in data if x['id'].startswith('gemm_') and x.get('numerically_validated') and x['status']=='measured']
write('gem5.csv',[dict(a=a['id'],b=b['id'],xpu_delta_ns=a['xpu_latency_ns']-b['xpu_latency_ns'],gem5_delta_cycles=a['gem5_cycles']-b['gem5_cycles']) for a,b in combinations(valid,2)])
print(len(rows),'trials',len(list(root.glob('*/result.json'))),'auto complete')
hist=read(Path('artifacts/heads_one512/branch_open.json'))['history']
full=[x for x in hist if len(x['steps'])==18 and not x.get('error')]
base=next(x for x in full if not any(x['plan'].values()))
rows=[]
for x in full:
    diff=[s['ns']-b['ns'] for s,b in zip(x['steps'],base['steps'])]
    rows.append(dict(**x['plan'],ns=sum(s['ns'] for s in x['steps']),delta_ns=sum(diff),changed=' '.join(f"{s['name']}={d:+}" for s,d in zip(x['steps'],diff) if d)))
write('layer18_archive.csv',rows)
data=[json.loads(s) for s in (root/'oracle.jsonl').read_text().splitlines()]
write('scale.csv',data[400:])
write('oracle.csv',[dict(graph=g,mode=m,n=len(sub),misses=sum(x[m]!=x['oracle'] for x in sub),queries=sum(x[m+'_queries'] for x in sub),max_loss_ns=max(x[m]-x['oracle'] for x in sub)) for g in sorted({x['graph'] for x in data[:400]}) for sub in [[x for x in data[:400] if x['graph']==g]] for m in ('exact','transition','all')])
