"""Run from repository root with PYTHONPATH=src and .venv-pt2/bin/python."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import yaml
from tensor_placement_optimizer.backends.archlab import ArchlabOptimizationSession
from tensor_placement_optimizer.physical_dp import optimize_physical_placements
from tensor_placement_optimizer.request import parse_optimization_request

# PT2 boundaries corresponding to the original launch calls.
LAYOUTS = {
    'minimax_dense_ffn': ((), [11]),
    'mla_q_kv_a_projection': ((), [4]),
    'residual_add_rmsnorm': ((), [12]),
    'glm52_residual_norm': ((), [16]),
    'deepseek_compressor_projection': ((), [8]),
    'glm52_dense_ffn': (('to_3',), [10, 5]),
    'tilelang_projection_norm_projection': (('matmul', 'to_8'), [1, 16, 1]),
}


def run(name, out):
    cuts, sizes = LAYOUTS[name]
    cfg = Path('examples/real_inputs', name+'.yaml')
    path = cfg.parent / yaml.safe_load(cfg.read_text())['source']
    if name in ('glm52_dense_ffn', 'deepseek_compressor_projection'):
        path = Path('artifacts/arch_retry', name+'.pt2')
    session = ArchlabOptimizationSession.from_request(parse_optimization_request(dict(
        schema_version=2, source=str(path.resolve()), hardware='A4E', output_policy='retain')),
        source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
    problem, domains, model = session.build_physical_segment_problem(cuts=cuts)
    if [len(s.operations) for s in model._segments] != sizes:
        raise ValueError(f'{name}: check PT2 launch boundaries')
    if name.startswith('tilelang'):
        a,b,c = model._segments
        op, = c.operations
        assert set(c.result_values)-set(op.outputs)=={'to_2'}
        model._segments = (a,b,replace(c,root_values=tuple(v for v in c.root_values
                                    if v.tensor_id in op.inputs),result_values=op.outputs))
    model = model.for_placement_domains(domains)
    # Preserve the audited Connect / Cut plan without fusing launch calls.
    groups = {'tilelang_projection_norm_projection': (0, 0, 1),
              'glm52_dense_ffn': (0, 0)}.get(name, (0,))
    report = optimize_once(problem, domains, model, kernel_groups=groups)
    report['kernel_groups'] = groups
    report.update(source=str(path.resolve()), sizes=sizes, cuts=cuts)
    (out / (name + '.json')).write_text(json.dumps(report, default=lambda v:v.to_dict(), indent=2))
    print(name, report.get('ns', report.get('error')), report['queries'], flush=True)
    return 'ns' in report


def optimize_once(problem, domains, model, *, kernel_groups, layers=None, pruning="mapping", cost_cache_size=256):
    """Inherit within groups and allow conversion across groups. No outer mask search or beam."""
    if layers is None:
        layers = []
    try:
        result = optimize_physical_placements(
            problem, domains, model, initial_input_policy='preplaced',
            kernel_groups=kernel_groups, cost_cache_size=cost_cache_size,
            transition_preselection=pruning != "none", mapping_baseline_pruning=pruning == "mapping",
            layer_statistics=layers)
    except ValueError as exc:
        return dict(error=str(exc), layers=layers,
                    queries=sum(layer['cost_queries'] for layer in layers))
    steps = []
    for decision in result.decisions:
        source = dict(decision.source_input_placements)
        requested = dict(decision.selected_input_placements)
        edges = {t: 'inherit' if source[t] == v else 'convert'
                 for t, v in requested.items() if t not in problem.graph_inputs}
        steps.append(dict(kernel=decision.kernel_id, ns=decision.latency_ns,
                          source=source, requested=requested, edges=edges,
                          outputs=dict(decision.output_placements)))
    return dict(ns=result.total_latency_ns, queries=result.stats.cost_queries,
                steps=steps, layers=layers)


if __name__ == '__main__':
    out = Path(tempfile.mkdtemp(prefix='single_dp7.',dir='artifacts'))
    print(out,flush=True)
    with ProcessPoolExecutor(max_workers=7) as pool:
        jobs = [pool.submit(run,name,out) for name in LAYOUTS]
        if not all([job.result() for job in jobs]):
            raise SystemExit(1)
