from __future__ import annotations

from collections.abc import Mapping
from itertools import product

from ...model import (
    BoundaryCandidate, KernelMappingContract, KernelSpec, Placement, TensorSpec,
    freeze,
)
from .placement import (
    dram_placement,
    placement_class,
    rsram_core0_placement,
    rsram_core_sharded_placement,
)
from .semantic import UnsupportedKernel, build_semantic_program
from .recipes import recipe_plans


PLACEMENT_CATALOG_VERSION = "xpu-placement-catalog/2"


def boundary_candidates(
    kernel: KernelSpec,
    tensors: Mapping[str, TensorSpec],
    input_placements: Mapping[str, Placement],
) -> tuple[BoundaryCandidate, ...]:
    """Return only boundary classes validated end to end against pinned XPU."""
    try:
        for tensor_id in kernel.inputs:
            placement_class(input_placements[tensor_id], tensors[tensor_id])
        build_semantic_program(kernel, tensors)
    except (KeyError, ValueError, UnsupportedKernel):
        return ()
    output = kernel.outputs[0]
    rank = len(tensors[output].shape)
    candidates = [
        BoundaryCandidate(((output, dram_placement(rank)),), "xpu-dram-replicated"),
        BoundaryCandidate(((output, rsram_core0_placement(rank)),), "xpu-rsram-core0"),
    ]
    if rank == 2 and tensors[output].shape[0][1] % 16 == 0:
        candidates.append(BoundaryCandidate(
            ((output, rsram_core_sharded_placement(rank)),),
            "xpu-rsram-core-sharded-axis0",
        ))
    return tuple(candidates)


def mapping_contracts(
    kernel: KernelSpec,
    tensors: Mapping[str, TensorSpec],
) -> tuple[KernelMappingContract, ...]:
    """Project authored mapping families into canonical tensor placements."""
    if len(kernel.outputs) != 1:
        return ()
    contracts = []
    for plan in recipe_plans(kernel.operation):
        sharded = plan.mapping_mode in {"all_cores_batch", "all_cores_query"}
        input_domains = []
        for tensor_id in kernel.inputs:
            tensor = tensors[tensor_id]
            rank = len(tensor.shape)
            dram = dram_placement(rank)
            if tensor.role == "parameter":
                input_domains.append((dram,))
            elif sharded and rank == 2 and tensor.shape[0][1] % 16 == 0:
                input_domains.append((dram, rsram_core_sharded_placement(rank)))
            elif not sharded:
                input_domains.append((dram, rsram_core0_placement(rank)))
            else:
                input_domains.append((dram,))
        output_id = kernel.outputs[0]
        output = tensors[output_id]
        rank = len(output.shape)
        output_domains = [dram_placement(rank)]
        if sharded and rank == 2 and output.shape[0][1] % 16 == 0:
            output_domains.append(rsram_core_sharded_placement(rank))
        elif not sharded:
            output_domains.append(rsram_core0_placement(rank))
        for inputs in product(*input_domains):
            for output_placement in output_domains:
                input_classes = tuple(
                    placement_class(placement, tensors[tensor_id])
                    for tensor_id, placement in zip(
                        kernel.inputs, inputs, strict=True
                    )
                )
                output_class = placement_class(output_placement, output)
                contract_id = "/".join((
                    plan.id, *input_classes, output_class,
                ))
                contracts.append(KernelMappingContract(
                    contract_id,
                    tuple(zip(kernel.inputs, inputs, strict=True)),
                    ((output_id, output_placement),),
                    freeze({
                        "mapping_mode": plan.mapping_mode,
                        "plan_id": plan.id,
                    }),
                ))
    return tuple(contracts)
