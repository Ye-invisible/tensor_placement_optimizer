from pathlib import Path
import json,csv

root=Path('artifacts/supplement')
rows=[]
for case in ('3','4','qb'):
    for size in ('32_1','128_1','128_2'):
        name=f'{case}_{size}'
        row=dict(case=name)
        for mode in ('fixed','group','inherit','semantic'):
            folder=root/f'{name}_{mode}'
            if mode=='semantic' and case=='qb':
                folder=root/f'{name}_semantic_checked'
            path=folder/'0.json'
            if not path.exists():
                print('pending',path)
                break
            data=json.loads(path.read_text())
            if mode=='fixed':
                groups=data['groups']
            assert data['groups']==groups
            row[mode+'_ns']=data.get('ns','未通')
            row[mode+'_queries']=sum(l['cost_queries'] for l in data['layers'])
            row[mode+'_seconds']=round(data['seconds'],1)
            if mode=='semantic':
                row['edges']=[(i,l['inherited_inputs']) for i,l in enumerate(data['layers']) if l['inherited_inputs']]
                row['stages']=len(data.get('steps',[]))
                if 'ns' in data:
                    assert row['stages']==len(groups)
                    assert sum(s['ns'] for s in data['steps'])==data['ns']
                    assert row['edges']==([(3,['matmul']),(5,['mul_2']),(7,['matmul_2'])] if case=='4' else [])
        else:
            print(row['case'],row['semantic_ns'],row['semantic_queries'],row['edges'])
            rows.append(row)
if len(rows)==9:
    with (root/'semantic_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
