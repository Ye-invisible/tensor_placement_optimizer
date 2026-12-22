"""Export three placement experiments derived from tilelang-samples to PT2."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

import torch
from torch import nn


BATCH = 32
HIDDEN = 128
INNER = 128
Q_RANK = 32
KV_RANK = 32
ROPE_DIM = 32


def _parameter(*shape: int, scale: float = 0.02) -> nn.Parameter:
    count = 1
    for extent in shape:
        count *= extent
    values = torch.linspace(-scale, scale, count, dtype=torch.float32)
    return nn.Parameter(values.reshape(shape).to(torch.bfloat16), requires_grad=False)


class DenseFfnBlock(nn.Module):
    """MiniMax dense FFN: projection -> clipped SwiGLU -> projection."""

    def __init__(self) -> None:
        super().__init__()
        self.w_gate_up = _parameter(HIDDEN, 2 * INNER)
        self.w_down = _parameter(INNER, HIDDEN)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projection = x @ self.w_gate_up
        gate, up = projection.chunk(2, dim=-1)
        gate = gate.clamp(max=7.0)
        up = up.clamp(min=-7.0, max=7.0)
        mid = (up + 1.0) * gate * torch.sigmoid(1.702 * gate)
        mid_bf16 = mid.to(torch.bfloat16)
        return mid_bf16.float() @ self.w_down.float()


class ResidualNormBlock(nn.Module):
    """Residual add followed by RMSNorm, returning both live values."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = _parameter(HIDDEN, scale=0.1)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        new_residual = x.float() + residual.float()
        inv_rms = torch.rsqrt(
            new_residual.square().mean(dim=-1, keepdim=True) + 1e-5
        )
        out = new_residual * inv_rms * self.weight.float()
        return out.to(torch.bfloat16), new_residual.to(torch.bfloat16)


class QKvAProjectionBlock(nn.Module):
    """One fused projection with three typed logical outputs."""

    def __init__(
        self,
        hidden: int = HIDDEN,
        q_rank: int = Q_RANK,
        kv_rank: int = KV_RANK,
        rope_dim: int = ROPE_DIM,
    ) -> None:
        super().__init__()
        # Store the source sample's [out, hidden] weight pre-transposed.  This
        # preserves the matmul while avoiding an unsupported runtime numpy_T.
        self.weight = _parameter(hidden, q_rank + kv_rank + rope_dim)
        self.q_rank = q_rank
        self.kv_rank = kv_rank
        self.rope_dim = rope_dim

    def forward(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        projected = hidden @ self.weight
        q, kv, rope = torch.split(
            projected, (self.q_rank, self.kv_rank, self.rope_dim), dim=-1
        )
        return q, kv, rope


@dataclass(frozen=True)
class BlockCase:
    name: str
    source: str
    factory: Callable[[], nn.Module]
    inputs: Callable[[], tuple[torch.Tensor, ...]]
    input_axes: dict[str, tuple[str, ...]]
    outputs: tuple[tuple[str, tuple[int, ...]], ...]
    logical_kernels: tuple[str, ...]


def _bf16(rows: int, columns: int) -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, rows * columns, dtype=torch.float32).reshape(
        rows, columns
    ).to(torch.bfloat16)


CASES = (
    BlockCase(
        "minimax_dense_ffn",
        "samples/minimax_m3/dense_ffn/dense_ffn_tilelang.py",
        DenseFfnBlock,
        lambda: (_bf16(BATCH, HIDDEN),),
        {"x": ("sequence", "hidden")},
        (("y", (BATCH, HIDDEN)),),
        ("gate_up_matmul", "clipped_swiglu", "down_matmul"),
    ),
    BlockCase(
        "residual_add_rmsnorm",
        "samples/glm_mla/residual_add_rmsnorm/residual_add_rmsnorm.py",
        ResidualNormBlock,
        lambda: (_bf16(BATCH, HIDDEN), _bf16(BATCH, HIDDEN).flip(0)),
        {
            "x": ("token", "hidden"),
            "residual": ("token", "hidden"),
        },
        (
            ("out", (BATCH, HIDDEN)),
            ("new_residual", (BATCH, HIDDEN)),
        ),
        ("residual_add", "rmsnorm"),
    ),
    BlockCase(
        "mla_q_kv_a_projection",
        "samples/glm_mla/q_kv_a_projection/q_kv_a_projection.py",
        QKvAProjectionBlock,
        lambda: (_bf16(BATCH, HIDDEN),),
        {"hidden": ("token", "hidden")},
        (
            ("q_latent", (BATCH, Q_RANK)),
            ("kv_latent", (BATCH, KV_RANK)),
            ("k_rope", (BATCH, ROPE_DIM)),
        ),
        ("fused_projection", "typed_split"),
    ),
)


def mla_qkv_a_projection_case(
    *, batch: int, hidden: int, q_rank: int, kv_rank: int, rope_dim: int
) -> BlockCase:
    """Return an auditable static-shape PT2 adaptation of the TileLang MLA kernel.

    The TileLang source accepts these five shape parameters.  This helper keeps
    the source operation (one projection followed by three typed splits) while
    making a larger profile explicit in the PT2 manifest.
    """
    if min(batch, hidden, q_rank, kv_rank, rope_dim) <= 0:
        raise ValueError("MLA dimensions must be positive")
    return BlockCase(
        "mla_q_kv_a_projection",
        "samples/glm_mla/q_kv_a_projection/q_kv_a_projection.py",
        lambda: QKvAProjectionBlock(hidden, q_rank, kv_rank, rope_dim),
        lambda: (_bf16(batch, hidden),),
        {"hidden": ("token", "hidden")},
        (
            ("q_latent", (batch, q_rank)),
            ("kv_latent", (batch, kv_rank)),
            ("k_rope", (batch, rope_dim)),
        ),
        ("fused_projection", "typed_split"),
    )


def _profile(case: BlockCase) -> dict:
    shapes = {
        name: list(tensor.shape)
        for name, tensor in zip(case.input_axes, case.inputs(), strict=True)
    }
    return {
        "schema_version": "saved-card-profiles/2",
        "scope": "card_local",
        "input_axes": {
            name: [
                {"label": axis, "role": axis}
                for axis in axes
            ]
            for name, axes in case.input_axes.items()
        },
        "profiles": [{
            "id": "default",
            "default_input_shapes": shapes,
            "options": {
                "mapping_mode": "core0",
                "entry_source_memory": "dram",
                "output_memory": "dram",
            },
        }],
    }


def _manifest(case: BlockCase) -> dict:
    module_outputs = case.factory().eval()(*case.inputs())
    module_outputs = (
        module_outputs if isinstance(module_outputs, tuple) else (module_outputs,)
    )
    return {
        "schema_version": 1,
        "name": case.name,
        "derived_from": case.source,
        "logical_kernels": list(case.logical_kernels),
        "inputs": [
            {"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            for (name, tensor) in zip(case.input_axes, case.inputs(), strict=True)
        ],
        "outputs": [
            {
                "name": name,
                "shape": list(shape),
                "dtype": str(output.dtype),
            }
            for (name, shape), output in zip(
                case.outputs, module_outputs, strict=True
            )
        ],
    }


def export_case(case: BlockCase, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{case.name}.pt2"
    module = case.factory().eval()
    program = torch.export.export(module, case.inputs())
    torch.export.save(
        program,
        destination,
        extra_files={
            "xroof.card.json": json.dumps(_profile(case), sort_keys=True),
            "placement.block.json": json.dumps(_manifest(case), sort_keys=True),
        },
    )
    return destination


def export_all(output_dir: str | Path) -> tuple[Path, ...]:
    return tuple(export_case(case, output_dir) for case in CASES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("pt2_real_blocks"),
    )
    parser.add_argument(
        "--mla-profile",
        nargs=5,
        type=int,
        metavar=("BATCH", "HIDDEN", "Q_RANK", "KV_RANK", "ROPE_DIM"),
        help="Export only an explicitly sized MLA Q/KV-A PT2 profile.",
    )
    args = parser.parse_args()
    if args.mla_profile:
        batch, hidden, q_rank, kv_rank, rope_dim = args.mla_profile
        case = mla_qkv_a_projection_case(
            batch=batch,
            hidden=hidden,
            q_rank=q_rank,
            kv_rank=kv_rank,
            rope_dim=rope_dim,
        )
        print(export_case(case, args.output_dir))
        return
    for path in export_all(args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
