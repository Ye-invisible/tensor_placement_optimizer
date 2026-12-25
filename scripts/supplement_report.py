from pathlib import Path
import json
root=Path('artifacts/supplement')
def read(p):
    return json.loads(p.read_text()) if p.exists() else {}
def fmt(x):
    if x is None:return '待回填'
    if isinstance(x,float):return f'{x:,.1f}'
    return f'{x:,}' if isinstance(x,int) else x
def ns(r):
    return r.get('ns','未通' if 'error' in r or 'failed_at' in r else None)
def line(*vals):return '|'+ '|'.join(map(fmt,vals))+'|'
perf=[];results=[];prune=[];pending=[];same=0
for k in ('3','4','qb'):
 for size in ('32_1','128_1','128_2'):
    case=k+'_'+size
    label=('5' if k=='qb' else k)+' · '+size.split('_')[0]+'×'+str(int(size[-1])*512)
    def trial(mode,index='0'):return read(root/(case+'_'+mode)/(index+'.json'))
    a=trial('auto','result')
    t=read(Path('artifacts/table345')/(case+'.json'))
    b=read(root/(case+'_baseline.json'))
    d=trial('fixed')
    for mode in ('fixed','transition','plain','group','inherit','auto'):
        if not (a if mode=='auto' else trial(mode)):pending.append(case+' '+mode)
    if a:
        assert a['operation_groups']==read(Path('artifacts/auto345')/case/'result.json')['operation_groups']
        if d:assert d['ns']==a['ns']
        same+=a['ns']==t['replay_ns']
    perf.append(line(label,len(t['steps']),a.get('seconds'),d.get('seconds'),t['build_s'],round(t['solve_s']*1000,2).__str__(),t['replay_s'],ns(a),t['replay_ns']))
    orig=ns(trial('auto'))
    gain=f"{1-ns(a)/orig:.1%}" if a and isinstance(orig,int) else '—'
    results.append(line(label,orig,ns(a),gain,ns(b.get('greedy',{})),ns(b.get('core0',{})),ns(trial('group')),ns(trial('inherit'))))
    def q(mode):
        r=trial(mode)
        return sum(x['cost_queries'] for x in r['layers']) if 'ns' in r else None
    x,y,z=map(q,('plain','transition','fixed'))
    prune.append(line(label,x,y,x-y if x and y else None,z,y-z if y and z else None,ns(trial('plain')),ns(d)))
b18=read(root/'18_baseline.json').get('greedy',{})
if not b18:pending.append('18 greedy')
status='、'.join(pending) if pending else '全部完成'
text=Path('docs/final/report.template').read_text()
for key,val in dict(PERF=perf,RESULTS=results,PRUNE=prune,STATUS=[status],SAME=[str(same)],G18=[fmt(ns(b18))]).items():
    text=text.replace('@'+key+'@','\n'.join(val))
dest=Path('docs/final/README.md')
dest.with_suffix('.tmp').write_text(text)
dest.with_suffix('.tmp').replace(dest)
print(status)
