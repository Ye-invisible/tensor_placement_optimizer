"""Export reduced real GLM/DeepSeek subgraphs with source and intake checks."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import torch
from torch import nn
from export_real_blocks_pt2 import BlockCase, export_case
from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.request import parse_optimization_request

ROOT = Path(__file__).resolve().parents[1]
GLM = 'samples/glm_5_2/transformer_block/'
DEEPSEEK = 'samples/deepseek_v4/transformer_block/kernels/compressor_projection_prefill_block.py'


def parameter(*shape):
    return nn.Parameter((torch.randn(*shape) * 0.05).bfloat16(), requires_grad=False)


class ResidualNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = parameter(128)

    def forward(self, x, residual):
        summed = (x.float() + residual.float()).bfloat16()
        inverse = torch.rsqrt(summed.float().square().mean(-1, keepdim=True) + 1e-5)
        normalized = (summed.float() * inverse).bfloat16()
        return (normalized.float() * self.weight.float()).bfloat16(), summed


class DenseFfn(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = parameter(128, 256)
        self.up = parameter(128, 256)
        self.down = parameter(256, 128)

    def forward(self, x, residual):
        gate = x.float() @ self.gate.float()
        up = x.float() @ self.up.float()
        mid = (gate * torch.sigmoid(gate) * up).bfloat16()
        delta = (mid.float() @ self.down.float()).bfloat16()
        return (residual.float() + delta.float()).bfloat16()


class CompressorProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.kv = parameter(128, 128)
        self.gate = parameter(128, 128)

    def forward(self, x):
        kv = (x.float() @ self.kv.float()).bfloat16()
        gate = (x.float() @ self.gate.float()).bfloat16()
        return kv.reshape(4, 32, 128), gate.reshape(4, 32, 128)


def source_function(path, name):
    """Load a pure reference without importing device-specific dependencies."""
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {'torch': torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def outputs(value):
    return value if isinstance(value, tuple) else (value,)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples-root', type=Path, default=Path('/home/yesimeng/projects/tilelang-samples'))
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'artifacts/deepseek_glm_inputs')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    norm_source = args.samples_root / GLM / 'support/reference.py'
    ffn_source = args.samples_root / GLM / 'support/ffn_reference.py'
    norm_ref = source_function(norm_source, 'residual_add_rms_norm_stage')
    ffn_ref = source_function(ffn_source, 'dense_stage_reference')
    specs = [
        ('glm52_residual_norm', ResidualNorm(), 2, GLM + 'kernels/residual_norm.py', ('residual_add', 'rmsnorm'), ('out', 'new_residual')),
        ('glm52_dense_ffn', DenseFfn(), 2, GLM + 'ffn.py', ('gate', 'up', 'swiglu', 'down', 'residual_add'), ('out',)),
        ('deepseek_compressor_projection', CompressorProjection(), 1, DEEPSEEK, ('kv_projection', 'gate_projection'), ('kv', 'gate')),
    ]
    records = []
    for name, module, arity, source, kernels, output_names in specs:
        rows = 128 if arity == 1 else 32
        inputs = tuple(torch.randn(rows, 128).bfloat16() for _ in range(arity))
        names = ('x', 'residual')[:arity]
        expected = outputs(module(*inputs))
        case = BlockCase(name, source, lambda: module, lambda: inputs,
                         {key: ('token', 'hidden') for key in names},
                         tuple((key, tuple(value.shape)) for key, value in zip(output_names, expected)), kernels)
        path = export_case(case, args.output_dir)
        loaded = torch.export.load(path).module()
        for seed in range(3):
            torch.manual_seed(seed)
            sample = tuple(torch.randn(rows, 128).bfloat16() for _ in range(arity))
            if seed == 2:
                sample = tuple(torch.zeros_like(value) for value in sample)
            if isinstance(module, ResidualNorm):
                reference = norm_ref(*sample, module.weight)
            elif isinstance(module, DenseFfn):
                reference = ffn_ref(sample[0], module.gate.T, module.up.T, module.down.T, sample[1])[-1]
            else:
                reference = tuple(torch.nn.functional.linear(sample[0].float(), weight.T.float()).bfloat16().reshape(4, 32, 128) for weight in (module.kv, module.gate))
            for target in (reference, module(*sample)):
                for actual, wanted in zip(outputs(loaded(*sample)), outputs(target), strict=True):
                    torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
        torch.save({'inputs': dict(zip(names, inputs)), 'outputs': dict(zip(output_names, expected))}, args.output_dir / f'{name}.fixtures.pt')
        request = {'schema_version': 2, 'source': str(path.resolve()), 'hardware': 'A4E'}
        (args.output_dir / f'{name}.request.json').write_text(json.dumps(request, indent=2) + '\n')
        session = XpuOptimizationSession.from_request(parse_optimization_request(request), source_root=ROOT / 'third_party/xpu-simulator')
        problem, domains, _ = session.build_physical_kernel_cut_problem()
        record = {'name': name, 'source': source, 'source_sha256': digest(args.samples_root / source), 'pt2': path.name, 'pt2_sha256': digest(path), 'inputs': {key: list(value.shape) for key, value in zip(names, inputs)}, 'semantic_validation': 'exact for two random inputs and zero input', 'kernel_count': len(problem.kernels), 'kernel_ids': [kernel.id for kernel in problem.kernels], 'candidate_counts': {t.id: len(domains.placements_for(t)) for t in problem.tensors}, 'intake': 'passed'}
        records.append(record)
        print(json.dumps(record), flush=True)
    manifest = {'schema_version': 1, 'shape_profile': 'reduced real subgraphs', 'dtype': 'BF16 with source FP32 accumulation', 'weights': 'synthetic seeded BF16, stored pre-transposed', 'seed': 42, 'torch_version': torch.__version__, 'samples_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=args.samples_root, text=True).strip(), 'reference_hashes': {str(p.relative_to(args.samples_root)): digest(p) for p in (norm_source, ffn_source)}, 'excluded': ['samples/placement_optimizer_blocks'], 'device_validation': 'pending TileLang/gem5 execution', 'deepseek_reference': 'independent linear expression transcribed from source GEMM and BF16 casts', 'cases': records}
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
