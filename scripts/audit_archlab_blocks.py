"""Measure independent preplaced Block inputs without DP pruning."""
import itertools
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import yaml
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.model import thaw
from tensor_placement_optimizer.request import parse_optimization_request


def audit(problem, domains, model):
    tensors = problem.tensors_by_id
    for i, kernel in enumerate(problem.kernels):
        if len(sys.argv) > 3 and kernel.id not in sys.argv[3:]:
            continue
        segment = model._segments[i]
        extra = {v.tensor_id for v in segment.root_values} - set(kernel.inputs)
        inventory = {n: next(p for p in domains.placements_for(tensors[n])
                             if thaw(p.attributes)['storage_domain'] == 'core0-rsram')
                     for n in extra}
        names = tuple(dict.fromkeys(kernel.inputs))
        options = []
        for name in names:
            t = tensors[name]
            raw = tuple(dict.fromkeys(domains.placements_for(t)))
            options.append(model.supported_placements_for(t, raw))
        groups = {}
        for combo in itertools.product(*options):
            attrs = [thaw(p.attributes) for p in combo]
            stores = {a['storage_domain'] for a in attrs}
            if stores == {'core0-rsram'}:
                key = 'C'
            elif 'all-core-rsram' in stores:
                key = 'A' if len(stores) == 1 else 'mixed'
                if not any(a['shard_factors'] for a in attrs):
                    key += '_replica'
            else:
                key = 'DRAM_present'
            row = groups.setdefault(key, dict(total=0, ok=0, ns=None, reasons=Counter()))
            row['total'] += 1
            inputs = dict(zip(names, combo))
            results = tuple(model.evaluate_fixed_inputs(kernel, tensors, inventory | inputs, {}, inputs))
            times = [r.latency_ns for r in results if r.feasible]
            if times:
                row['ok'] += 1
                if row['ns'] is None or min(times) < row['ns']:
                    row.update(ns=min(times), best=dict(zip(names, attrs)))
            else:
                reason = ' | '.join(dict.fromkeys(m for r in results for m in r.diagnostics))
                row['reasons'][reason or 'unspecified'] += 1
        print(json.dumps(dict(block=kernel.id, passthrough=sorted(extra), inputs=names, outputs=kernel.outputs,
                              groups=groups)), flush=True)


if __name__ == '__main__':
    path, root = map(Path, sys.argv[1:3])
    req = parse_optimization_request(yaml.safe_load(path.read_text()), base_dir=path.resolve().parent)
    session = ArchlabOptimizationSession.from_request(replace(req, output_policy='retain'), source_root=root)
    for mode, build in [('auto', session.build_physical_segment_problem),
                        ('kernel', session.build_physical_kernel_cut_problem)]:
        print(json.dumps(dict(mode=mode, request=str(path))), flush=True)
        audit(*build())
