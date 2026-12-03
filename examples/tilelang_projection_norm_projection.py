"""PT2 intake for the real TileLang projection/norm/projection block.

The source of truth for launch boundaries and placements remains the audited
conversion under tilelang-samples/samples/placement_optimizer_blocks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn


TOKENS = 128
FEATURES = 512
EPSILON = 1e-5
DEFAULT_TILELANG_SAMPLES = Path(
    "/home/yesimeng/projects/tilelang-samples"
)


class ProjectionNormProjection(nn.Module):
    """Placement-free PyTorch semantics matching the three TileLang launches."""

    def __init__(self) -> None:
        super().__init__()
        self.w0 = nn.Parameter(torch.empty(FEATURES, FEATURES, dtype=torch.bfloat16))
        self.gamma = nn.Parameter(torch.empty(FEATURES, dtype=torch.bfloat16))
        self.w1 = nn.Parameter(torch.empty(FEATURES, FEATURES, dtype=torch.bfloat16))
        with torch.no_grad():
            torch.manual_seed(20261126)
            self.w0.normal_(mean=0.0, std=0.02)
            self.gamma.fill_(1.0)
            self.w1.normal_(mean=0.0, std=0.02)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        projected = x @ self.w0
        # The TileLang kernel explicitly rounds the residual boundary to BF16.
        new_residual = (projected.float() + residual.float()).to(torch.bfloat16)
        squared = new_residual.float().square()
        inv_rms = torch.rsqrt(squared.mean(dim=-1, keepdim=True) + EPSILON)
        normalized = (new_residual.float() * inv_rms).to(torch.bfloat16)
        normalized = (normalized.float() * self.gamma.float()).to(torch.bfloat16)
        output = normalized @ self.w1
        return output, new_residual


def example_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.linspace(
        -1.0, 1.0, TOKENS * FEATURES, dtype=torch.float32
    ).reshape(TOKENS, FEATURES).to(torch.bfloat16)
    return values, torch.flip(values, dims=(1,))


def export_pt2(destination: Path) -> Path:
    program = torch.export.export(ProjectionNormProjection().eval(), example_inputs())
    profile = {
        "schema_version": "saved-card-profiles/2",
        "scope": "card_local",
        "input_axes": {
            "x": [
                {"label": "T", "role": "batch"},
                {"label": "C_IN", "role": "feature"},
            ],
            "residual": [
                {"label": "T", "role": "batch"},
                {"label": "C_MID", "role": "feature"},
            ],
        },
        "profiles": [{
            "id": "tilelang_128x512",
            "default_input_shapes": {
                "x": [TOKENS, FEATURES],
                "residual": [TOKENS, FEATURES],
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


def load_tilelang_baseline(samples_root: Path) -> dict:
    import yaml

    relative = Path(
        "samples/placement_optimizer_blocks/optimizer/"
        "projection_norm_projection/manual_baseline.yaml"
    )
    source = samples_root / relative
    baseline = yaml.safe_load(source.read_text(encoding="utf-8"))
    return {
        "kind": "measured_tilelang_gem5_baseline",
        "source": str(source.resolve()),
        "source_commit": baseline["source"]["commit"],
        "launches": baseline["launches"],
        "gem5_cycles": baseline["gem5_cycles"],
        "total_gem5_cycles": sum(baseline["gem5_cycles"].values()),
        "comparison_warning": (
            "gem5 cycles and XPU simulated nanoseconds are different evidence domains"
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--tilelang-samples", type=Path, default=DEFAULT_TILELANG_SAMPLES
    )
    parser.add_argument("--baseline-output", type=Path)
    args = parser.parse_args(argv)

    path = export_pt2(args.output.resolve())
    baseline_path = args.baseline_output or path.with_suffix(".tilelang-baseline.json")
    baseline = load_tilelang_baseline(args.tilelang_samples.resolve())
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(
        json.dumps(baseline, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(path)
    print(baseline_path.resolve())


if __name__ == "__main__":
    main()
