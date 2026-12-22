"""Export a BF16 MatMul -> SiLU -> ReLU placement benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn


class SupportedMatmulChain(nn.Module):
    def __init__(self, k: int, n: int):
        super().__init__()
        self.projection = nn.Linear(k, n, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        return torch.relu(torch.nn.functional.silu(self.projection(x)))


def export(destination: Path, *, m: int = 128, k: int = 128, n: int = 128):
    torch.manual_seed(42)
    model = SupportedMatmulChain(k, n).eval()
    x = torch.randn(m, k, dtype=torch.bfloat16)
    program = torch.export.export(model, (x,))
    profile = {
        'schema_version': 'saved-card-profiles/2',
        'scope': 'card_local',
        'profiles': [{
            'id': 'default',
            'default_input_shapes': {'x': [m, k]},
            'options': {
                'mapping_mode': 'core0',
                'entry_source_memory': 'dram',
                'output_memory': 'dram',
            },
        }],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.export.save(program, destination, extra_files={'xroof.card.json': json.dumps(profile)})
    restored = torch.export.load(destination).module()
    for seed in (42, 43, 44):
        torch.manual_seed(seed)
        sample = torch.randn_like(x)
        torch.testing.assert_close(restored(sample), model(sample), rtol=0, atol=0)
    print(f'Exported and verified {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path, nargs='?', default=Path('artifacts/supported_placement_benchmark/input.pt2'))
    parser.add_argument('--m', type=int, default=128)
    parser.add_argument('--k', type=int, default=128)
    parser.add_argument('--n', type=int, default=128)
    args = parser.parse_args()
    if min(args.m, args.k, args.n) <= 0:
        parser.error('M, K, and N must be positive')
    export(args.output, m=args.m, k=args.k, n=args.n)
