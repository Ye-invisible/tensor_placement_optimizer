"""Print initial XPU blocks for the real PT2 requests, without cost queries."""
from pathlib import Path
import yaml
from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.partition_search import block_boundaries
from tensor_placement_optimizer.request import parse_optimization_request


def inspect(path):
    request = parse_optimization_request(yaml.safe_load(path.read_text()), base_dir=path.resolve().parent)
    session = XpuOptimizationSession.from_request(request, source_root=Path("third_party/xpu-simulator"))
    cuts = block_boundaries(session)
    stages = session.partition(cuts).stages
    ops = session.source.program.operations
    assert [op.id for stage in stages for op in stage.program.operations] == [op.id for op in ops]
    problem, _, _ = session.build_physical_segment_problem(cuts)
    assert len(problem.kernels) == len(stages) == len(cuts) + 1
    print(path.stem, len(ops), 'ops ->', len(stages), 'blocks', cuts)
    for i, stage in enumerate(stages, 1):
        print(f'  B{i}', ' -> '.join(op.id for op in stage.program.operations))


if __name__ == "__main__":
    for path in sorted(Path("examples/real_inputs").glob("*.yaml")):
        inspect(path)
