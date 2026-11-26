"""Small PyTorch blocks for placement-optimizer experiments.

The blocks deliberately stay inside the XPU adapter's currently validated
operator set: BF16 Linear, GELU/SiLU/ReLU, and elementwise multiply.  They are
models of placement decisions, not performance claims about a particular XPU.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F


BATCH = 32
FEATURES = 32


class LinearChain(nn.Module):
    """Three-kernel control: contract -> map -> contract."""

    def __init__(self) -> None:
        super().__init__()
        self.up = nn.Linear(FEATURES, 64, bias=False, dtype=torch.bfloat16)
        self.down = nn.Linear(64, FEATURES, bias=False, dtype=torch.bfloat16)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(value)))


class GatedFfn(nn.Module):
    """Branch/join case with two live projections and a multiply handoff."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Linear(FEATURES, 64, bias=False, dtype=torch.bfloat16)
        self.up = nn.Linear(FEATURES, 64, bias=False, dtype=torch.bfloat16)
        self.down = nn.Linear(64, FEATURES, bias=False, dtype=torch.bfloat16)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.gate(value)) * self.up(value)
        return self.down(gated)


class WidthChangingChain(nn.Module):
    """Alternating feature sizes make one uniform placement less attractive."""

    def __init__(self) -> None:
        super().__init__()
        self.expand = nn.Linear(FEATURES, 128, bias=False, dtype=torch.bfloat16)
        self.squeeze = nn.Linear(128, 64, bias=False, dtype=torch.bfloat16)
        self.restore = nn.Linear(64, FEATURES, bias=False, dtype=torch.bfloat16)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = F.relu(self.expand(value))
        value = F.gelu(self.squeeze(value))
        return self.restore(value)


class SharedActivationFanout(nn.Module):
    """One resident value has two consumers and remains live across both."""

    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Linear(FEATURES, 64, bias=False, dtype=torch.bfloat16)
        self.left = nn.Linear(64, FEATURES, bias=False, dtype=torch.bfloat16)
        self.right = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shared = F.relu(self.shared(value))
        return self.left(shared), self.right(shared)


@dataclass(frozen=True)
class BlockCase:
    name: str
    factory: Callable[[], nn.Module]
    purpose: str
    expected_kernel_count: int


BLOCK_CASES = (
    BlockCase(
        "linear_chain",
        LinearChain,
        "control for whole-program versus per-kernel cutting",
        3,
    ),
    BlockCase(
        "gated_ffn",
        GatedFfn,
        "branch/join, simultaneous liveness, and multiply handoff",
        5,
    ),
    BlockCase(
        "width_changing_chain",
        WidthChangingChain,
        "placement switching when intermediate feature widths change",
        5,
    ),
    BlockCase(
        "shared_activation_fanout",
        SharedActivationFanout,
        "conversion reuse for a value consumed by two later kernels",
        4,
    ),
)


def make_block(name: str) -> nn.Module:
    """Construct a deterministically initialized evaluation block."""

    case = next((item for item in BLOCK_CASES if item.name == name), None)
    if case is None:
        choices = ", ".join(item.name for item in BLOCK_CASES)
        raise ValueError(f"unknown block {name!r}; choose one of: {choices}")
    with torch.random.fork_rng():
        torch.manual_seed(20261126)
        return case.factory().eval()


def example_inputs() -> tuple[torch.Tensor]:
    values = torch.linspace(-1.0, 1.0, BATCH * FEATURES, dtype=torch.float32)
    return (values.reshape(BATCH, FEATURES).to(torch.bfloat16),)


def export_block(name: str, destination: str | Path) -> Path:
    """Export a case with the static profile consumed by the XPU importer."""

    destination = Path(destination)
    program = torch.export.export(make_block(name), example_inputs())
    profile = {
        "schema_version": "saved-card-profiles/2",
        "scope": "card_local",
        "input_axes": {
            "value": [
                {"label": "batch", "role": "batch"},
                {"label": "feature", "role": "feature"},
            ]
        },
        "profiles": [
            {
                "id": "default",
                "default_input_shapes": {"value": [BATCH, FEATURES]},
                "options": {
                    "mapping_mode": "core0",
                    "entry_source_memory": "dram",
                    "output_memory": "dram",
                },
            }
        ],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.export.save(
        program,
        destination,
        extra_files={"xroof.card.json": json.dumps(profile)},
    )
    return destination
