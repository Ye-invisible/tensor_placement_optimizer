"""Count KV request equivalence classes before pruning without merging DP states."""
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import json
import sys

import tensor_placement_optimizer.physical_dp as dp
import run_layer0_once

requests = dp._layer_requests

class Finished(Exception):
    pass

def count(labels,kernel,*args,**kwargs):
    if kernel.id != 'segment_2':
        yield from requests(labels,kernel,*args,**kwargs)
        return
    projected, complete = Counter(), Counter()
    for label,current,selected,identity,arriving in requests(labels,kernel,*args,**kwargs):
        key = tuple((t,current[t],selected[t]) for t in kernel.inputs)
        projected[key]+=1
        complete[key,label.state,tuple((k,v.signature) for k,v in label.artifacts)]+=1
    report = dict(inputs=kernel.inputs,states=len(labels),requests=sum(projected.values()),
                  distinct_input_pairs=len(projected),distinct_full=len(complete),
                  multiplicity=Counter(projected.values()))
    print(report)
    Path('artifacts/heads_one512/kv_projection.json').write_text(json.dumps(report,indent=2))
    raise Finished

if __name__=='__main__':
    with patch.object(dp,'_layer_requests',count),patch.object(sys,'argv',['profile','512','--heads','--single']):
        try:
            run_layer0_once.run(512)
        except Finished:
            pass
