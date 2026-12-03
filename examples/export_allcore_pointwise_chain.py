from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn


TOKENS = 128
FEATURES = 512


class AllCorePointwiseChain(nn.Module):
    """Residual-style Add -> SiLU -> Mul placement search workload."""

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        summed = x + residual
        activated = torch.nn.functional.silu(summed)
        return activated * scale


def example_inputs():
    values = torch.linspace(
        -1.0, 1.0, TOKENS * FEATURES, dtype=torch.float32
    ).reshape(TOKENS, FEATURES).to(torch.bfloat16)
    residual = torch.flip(values, dims=(0,))
    scale = torch.linspace(
        0.5, 1.5, FEATURES, dtype=torch.float32
    ).repeat(TOKENS, 1).to(torch.bfloat16)
    return values, residual, scale


def export_pt2(destination: Path) -> Path:
    program = torch.export.export(
        AllCorePointwiseChain().eval(), example_inputs()
    )
    profile = {
        "schema_version": "saved-card-profiles/2",
        "scope": "card_local",
        "input_axes": {
            name: [
                {"label": "token", "role": "batch"},
                {"label": "hidden", "role": "feature"},
            ]
            for name in ("x", "residual", "scale")
        },
        "profiles": [{
            "id": "pointwise_128x512",
            "default_input_shapes": {
                name: [TOKENS, FEATURES]
                for name in ("x", "residual", "scale")
            },
            "options": {
                "mapping_mode": "core0",
                "entry_source_memory": "dram",
                "output_memory": "dram",
            },
        }],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.export.save(
        program,
        destination,
        extra_files={"xroof.card.json": json.dumps(profile)},
    )
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=Path("artifacts/allcore_pointwise_chain.pt2"),
    )
    args = parser.parse_args()
    print(export_pt2(args.output.resolve()))


if __name__ == "__main__":
    main()
