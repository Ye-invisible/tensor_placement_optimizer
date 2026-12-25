from cut23_compare import *
def test(pair):
    a,b=pair
    plan=json.loads((out/'comparison.json').read_text())[0]['plan']
    plan.update(dense_0=a,dense_1=a,dense_5=b)
    expected={x:v for n in ['dense_0','dense_1'] for x,v in rows[n][a]['outputs'].items()}
    plan['dense_2']=next(i for i in domains['dense_2'] if rows['dense_2'][i]['inputs']==expected)
    try:
        steps=validate(plan)
        print(pair,steps[-5:])
        return dict(ns=sum(v for _,v in steps),steps=steps,plan=plan,changes=summarize(plan))
    except ValueError as e:
        return dict(error=str(e))
if __name__=='__main__':
    with mp.get_context('fork').Pool(6) as pool:
        results=pool.map(test,[(a,b) for a in [11,13] for b in [9,11,13]])
    (out/'matched.json').write_text(json.dumps(results,indent=2))
