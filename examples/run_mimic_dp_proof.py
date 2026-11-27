from __future__ import annotations

import argparse
import json
from pathlib import Path

from tensor_placement_optimizer.backends.mimic_placed_block import (
    MimicPlacedBlockCostModel,
)
from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.model import KernelSpec, OptimizationProblem
from tensor_placement_optimizer.physical_dp import optimize_physical_placements
from tensor_placement_optimizer.request import parse_optimization_request


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--xpu-root", type=Path, default=Path("third_party/xpu-simulator"))
    parser.add_argument("--hardware", default="A4E")
    parser.add_argument("--beam-width", type=int)
    args = parser.parse_args()
    if args.beam_width is not None and args.beam_width <= 0:
        parser.error("--beam-width must be a positive integer")

    source = args.source.resolve()
    if source.suffix != ".pt2":
        parser.error("source must be a saved .pt2 artifact")
    request = parse_optimization_request({
        "schema_version": 2,
        "source": str(source),
        "hardware": args.hardware,
        "advanced": {"input_shapes": _pt2_input_shapes(source)},
    })
    intake = XpuOptimizationSession.from_request(
        request, source_root=args.xpu_root.resolve()
    )
    problem, domains, _xpu_cost_model = (
        intake.build_physical_kernel_cut_problem()
    )
    problem = _remove_partition_passthrough_outputs(problem)
    placement_domains = {
        tensor.id: domains.placements_for(tensor) for tensor in problem.tensors
    }
    model = MimicPlacedBlockCostModel(placement_domains, seed=args.seed)
    result = optimize_physical_placements(
        problem, domains, model, max_labels_per_stage=args.beam_width
    )
    report = {
        "source": str(source),
        "seed": args.seed,
        "search_mode": "beam" if args.beam_width is not None else "exact",
        "beam_width": args.beam_width,
        "kernel_count": len(problem.kernels),
        "kernels": [kernel.id for kernel in problem.kernels],
        "total_latency_ns": result.total_latency_ns,
        "decisions": [{
            "kernel_id": item.kernel_id,
            "latency_ns": item.latency_ns,
            "evidence_digest": item.evidence_digest,
        } for item in result.decisions],
        "queries": model.records_as_dicts(),
    }
    args.record.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "source": str(source),
        "seed": args.seed,
        "kernel_count": len(problem.kernels),
        "total_latency_ns": result.total_latency_ns,
        "query_count": len(model.records),
        "record": str(args.record),
    }, indent=2))


def _remove_partition_passthrough_outputs(problem: OptimizationProblem):
    """Remove already-live values repeated as PT2 partition stage outputs."""
    available = set(problem.graph_inputs)
    kernels = []
    for kernel in problem.kernels:
        produced = tuple(name for name in kernel.outputs if name not in available)
        if produced:
            kernels.append(KernelSpec(
                kernel.id, kernel.operation, kernel.inputs, produced,
                kernel.attributes,
            ))
            available.update(produced)
    return OptimizationProblem(
        problem.tensors, tuple(kernels), problem.graph_inputs,
        problem.graph_outputs, problem.initial_placements,
        problem.required_output_placements,
    )


def _pt2_input_shapes(source: Path):
    import torch

    program = torch.export.load(source)
    nodes = {node.name: node for node in program.graph.nodes}
    result = {}
    for name in program.graph_signature.user_inputs:
        value = nodes[name].meta.get("val")
        shape = getattr(value, "shape", None)
        if shape is None or any(not isinstance(extent, int) for extent in shape):
            raise ValueError(
                f"PT2 user input {name!r} must have a static tensor shape"
            )
        result[name] = list(shape)
    return result


if __name__ == "__main__":
    main()
