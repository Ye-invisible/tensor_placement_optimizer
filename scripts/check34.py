from run_launch7 import LAYOUTS, optimize_once, ArchlabOptimizationSession, parse_optimization_request, Path, yaml, json, run as run_original
def run(name, out):
    cuts, sizes = LAYOUTS[name]
    cfg = Path('examples/real_inputs', name+'.yaml')
    path = cfg.parent / yaml.safe_load(cfg.read_text())['source']
    session = ArchlabOptimizationSession.from_request(parse_optimization_request(dict(
        schema_version=2, source=str(path.resolve()), hardware='A4E', output_policy='retain')),
        source_root=Path.home()/'archlab-2.7.2-source/xpu-simulator-v2.7.2')
    problem, domains, model = session.build_physical_segment_problem(cuts=cuts)
    if [len(s.operations) for s in model._segments] != sizes:
        raise ValueError(f'{name}: check PT2 launch boundaries')
    model = model.for_placement_domains(domains)
    groups = tuple(range(len(sizes)))
    report = optimize_once(problem, domains, model, kernel_groups=groups)
    report['kernel_groups'] = groups
    report.update(source=str(path.resolve()), sizes=sizes, cuts=cuts)
    (out / (name + '.json')).write_text(json.dumps(report, default=lambda v:v.to_dict(), indent=2))
    print(name, report.get('ns', report.get('error')), report['queries'], flush=True)
    return 'ns' in report
out = Path('artifacts/ffn34')
out.mkdir(exist_ok=True)
run_original("tilelang_projection_norm_projection", out)
name = 'minimax_dense_ffn'
for cuts, sizes in [(('matmul','mul_2'),[1,9,1]),(('matmul','getitem_1','mul_2'),[1,2,7,1])]:
    LAYOUTS[name] = cuts, sizes
    run(name,out)
    (out/(name+'.json')).rename(out/f'ffn{len(sizes)}.json')
