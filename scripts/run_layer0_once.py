"""Run full graph with one search. Usage: run_layer0_once.py 6144 or 512."""
from collections import Counter
import json
from pathlib import Path
import signal
import sys
from time import monotonic
from unittest.mock import patch
from run_launch7 import ArchlabOptimizationSession, parse_optimization_request, optimize_once
from layer0_boundaries import GROUPS, separate_launches

def run(width):
    folder = {6144:'glm52_nocast',512:'small512_bf16'}[width]
    heads = '--heads' in sys.argv
    if heads:
        assert width == 512
        folder='heads_one512' if '--single' in sys.argv else 'heads512'
    source = Path('artifacts', folder, 'layer0.pt2').resolve()
    session = ArchlabOptimizationSession.from_request(parse_optimization_request(dict(
        schema_version=2, source=str(source), hardware='A4E', output_policy='retain')),
        source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
    ops = session.source.program.operations
    if heads:
        assert len(ops)==777 and ops[67].outputs[0]=="matmul" and ops[776].outputs[0]=="add_42"
    elif len(ops)!=729 or any(v not in ops[i].outputs for i,v,_ in GROUPS):
        raise ValueError('Unrecognized graph')
    names,(p,d,m)=separate_launches(session)
    strict = "--all-cores" in sys.argv
    if strict:
        from tensor_placement_optimizer.physical_domain import FilteredPhysicalPlacementDomainProvider
        d=FilteredPhysicalPlacementDomainProvider(d,("all-core-rsram",))
    elif "--local" in sys.argv:
        from tensor_placement_optimizer.physical_domain import FilteredPhysicalPlacementDomainProvider
        d=FilteredPhysicalPlacementDomainProvider(d,("core0-rsram","global-dram"))
    m=m.for_placement_domains(d)
    # Recover the previous ten groups, preserving producer/consumer edges
    # even across skips. index_q was eliminated in this reference export.
    membership = {n:i for i,(_,_,label) in enumerate(GROUPS) for n in label.split()}
    membership["index_k"] = membership["index_k_gate"]
    groups = tuple(membership[n] for n in names)
    pruning = 'none' if '--no-preselection' in sys.argv else 'transition' if '--transition-only' in sys.argv else 'mapping'
    profile = '--profile' in sys.argv
    if profile and '--open' in sys.argv:
        groups = None
    original=m.evaluate_fixed_inputs
    counts={}
    outputs = {}
    class Progress(list):
        def append(self, layer):
            super().append(layer)
            layer["distinct_outputs"] = len(outputs.get(layer["kernel_id"],set()))
            print(json.dumps(layer),flush=True)
            if "--through-kv" in sys.argv and layer["kernel_id"] == "segment_2" and layer["completed"]:
                raise PrefixComplete
    layers=Progress()
    def observe(k,*args,**kwargs):
        row=counts.setdefault(k.id,Counter())
        results=original(k,*args,**kwargs)
        if any(r.feasible for r in results):
            row['feasible']+=1
            outputs.setdefault(k.id,set()).update(r.output_placements for r in results if r.feasible)
        else:
            row[str(results[0].diagnostics)[:130] if results else 'empty']+=1
        return results
    class PrefixComplete(BaseException): pass
    class BudgetExpired(BaseException): pass
    def stop(*_):
        raise BudgetExpired('search budget exhausted')
    signal.signal(signal.SIGALRM,stop)
    start=monotonic()
    budget = int(sys.argv[sys.argv.index("--timeout")+1]) if "--timeout" in sys.argv else 180
    if budget <= 0:
        raise ValueError("timeout must be positive")
    signal.alarm(budget)
    try:
        with patch.object(m,'evaluate_fixed_inputs',observe):
            report=optimize_once(p,d,m,layers=layers,kernel_groups=groups,pruning=pruning, cost_cache_size=0 if "--no-cache" in sys.argv else 256)
    except PrefixComplete:
        report=dict(prefix="through kv", layers=layers)
    except BudgetExpired as exc:
        report=dict(error=str(exc),layers=layers)
    finally:
        signal.alarm(0)
    report.update(pruning=pruning,kernel_groups=groups,width=width,groups=names,inputs=[k.inputs for k in p.kernels],seconds=monotonic()-start,counts=counts)
    path=source.with_name('grouped_all_cores.json' if strict else 'grouped_local.json' if '--local' in sys.argv else 'grouped_full.json')
    if profile:
        path = path.with_name('profile_' + ('open_' if groups is None else '') + path.name)
    if pruning != "mapping":
        path=path.with_name(pruning+"_"+path.name)
    if "--timeout" in sys.argv:
        path=path.with_stem(path.stem+f"_{budget}s")
    path=path.with_stem(path.stem+("_nocache" if "--no-cache" in sys.argv else "_cached")+("_kv" if "--through-kv" in sys.argv else ""))
    path.write_text(json.dumps(report,default=lambda v:v.to_dict(),indent=2))
    print(width,report.get('error',report.get('ns')),[(k,sum(v.values()),v['feasible']) for k,v in counts.items()])
if __name__=='__main__':
    run(int(sys.argv[1]))
