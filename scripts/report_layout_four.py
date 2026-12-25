import csv,json
from pathlib import Path
folder=Path('artifacts/layout_four')
labels={1:'RR',2:'RN',4:'NR',5:'NN',10:'RM',13:'NM',28:'MR',29:'MN',37:'MM'}
rows=[]
for path in folder.glob('*.json'):
    size,norm,code=path.stem.split('_')
    r=json.loads(path.read_text())
    steps=r['steps']
    if r['ns']:
        assert [s['cores'] for s in steps[1:]]==[16]*3
        assert sum(s['ns'] for s in steps)==r['ns']
    rows.append([int(size),int(norm),'/'.join(labels[i] for i in r['plan'].values()),r['ns'],
                 ','.join(s['name'] for s in steps if not s['complete']),str(r['error'] or ''),path.name])
with (folder/'results.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['tokens','norm_split','QA/KV/KPE (mesh row then col, M token N output R replicate)','ns','timing_incomplete','error','file'])
    w.writerows(sorted(rows))
print(len(rows))
for m in (32,128,256,384):
    good=sorted((r[3],r[2],r[4]) for r in rows if r[0]==m and r[3])
    print(m,len(good),good[:1],good[-1:])
