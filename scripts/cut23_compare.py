from cut18_probe import L
import full18_local
L.out=L.root/'cut23'
from full18_search import validate, rows, domains, names, summarize, json, out
import multiprocessing as mp

def compare(mode):
    live={}
    plan={}
    for n in names:
        multi=any(n.startswith(s) for s in mode)
        def rank(i):
            r=rows[n][i]
            return (sum(x in live and live[x]!=v for x,v in r['inputs'].items()) if not multi else 0,r['ns'])
        candidates=[i for i in domains[n] if all((v['attributes']['owner']=='all_cores')==multi for v in rows[n][i]['outputs'].values())]
        plan[n]=min(candidates,key=rank)
        r=rows[n][plan[n]]
        live.update(r['inputs'])
        live.update(r['outputs'])
    try:
        steps=validate(plan)
        result=dict(mode=mode,ns=sum(v for _,v in steps),steps=steps,plan=plan,changes=summarize(plan))
        print(mode,result['ns'],steps)
    except ValueError as e:
        result=dict(mode=mode,error=str(e),plan=plan)
        print(result)
    return result

if __name__=='__main__':
    with mp.get_context('fork').Pool(5) as pool:
        reports=pool.map(compare,[(),('dense_',),('qb_0',),('index_k_0',),('qb_0','index_k_0','dense_')])
    (out/'comparison.json').write_text(json.dumps(reports,indent=2))
