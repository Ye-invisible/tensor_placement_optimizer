from __future__ import annotations

import hashlib
import json
from itertools import product

from ..model import (
    BoundaryCandidate,
    InputPlacementCandidate,
    InputPreparationCost,
    KernelMappingContract,
    Placement,
    TransitionCost,
    freeze,
    thaw,
)


def axis_placement(axis_mapping: tuple[str | None, ...]) -> Placement:
    return Placement(
        "axis-analytical",
        "tensor",
        freeze({
            "memory": "device",
            "axis_placement": axis_mapping,
            "partial_state": None,
            "local_format": "row_major",
        }),
    )


def _axis_mapping(placement: Placement, tensor_rank: int) -> tuple[str | None, ...]:
    if placement.backend != "axis-analytical" or placement.kind != "tensor":
        raise ValueError("expected an axis-analytical tensor placement")
    value = thaw(placement.attributes)
    mapping = tuple(value["axis_placement"])
    if len(mapping) != tensor_rank:
        raise ValueError("axis placement rank disagrees with tensor")
    if any(axis not in {None, "row", "col"} for axis in mapping):
        raise ValueError("axis placement uses an unknown physical axis")
    return mapping


class AxisAnalyticalCostModel:
    """Deterministic reference backend for placement-conversion DP behavior."""

    def __init__(
        self,
        *,
        all_gather_latency_ns: int = 30,
        replicated_kernel_latency_ns: int = 20,
        sharded_kernel_latency_ns: int = 80,
    ) -> None:
        self.all_gather_latency_ns = all_gather_latency_ns
        self.replicated_kernel_latency_ns = replicated_kernel_latency_ns
        self.sharded_kernel_latency_ns = sharded_kernel_latency_ns

    @property
    def identity(self) -> str:
        return "axis-analytical-v1"

    def input_candidates(self, kernel, tensors, input_placements):
        choices = []
        for tensor_id in kernel.inputs:
            current = input_placements[tensor_id]
            replicated = axis_placement((None,) * len(tensors[tensor_id].shape))
            choices.append((current,) if current == replicated else (current, replicated))
        return tuple(
            InputPlacementCandidate(
                tuple(zip(kernel.inputs, selected, strict=True)),
                "identity" if all(
                    input_placements[name] == placement
                    for name, placement in zip(kernel.inputs, selected, strict=True)
                ) else "all-gather",
            )
            for selected in product(*choices)
        )

    def prepare_inputs(
        self, kernel, tensors, input_placements, input_artifacts,
        requested_input_placements,
    ):
        conversions = []
        for tensor_id in kernel.inputs:
            source = _axis_mapping(
                input_placements[tensor_id], len(tensors[tensor_id].shape)
            )
            target = _axis_mapping(
                requested_input_placements[tensor_id], len(tensors[tensor_id].shape)
            )
            if source == target:
                continue
            if target != (None,) * len(target) or not any(source):
                return InputPreparationCost(
                    False, diagnostics=(f"{tensor_id}: unsupported reshard",)
                )
            conversions.append((tensor_id, source, target))
        latency = len(conversions) * self.all_gather_latency_ns
        payload = {
            "conversions": conversions,
            "kernel": kernel.id,
            "latency_ns": latency,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()
        return InputPreparationCost(
            True,
            latency,
            tuple(sorted(requested_input_placements.items())),
            freeze({"conversions": len(conversions), "kind": "all_gather"}),
            evidence_digest=digest,
            input_artifacts=tuple(sorted(input_artifacts.items())),
        )

    def boundary_candidates(self, kernel, tensors, input_placements):
        return (BoundaryCandidate(tuple(
            (tensor_id, axis_placement((None,) * len(tensors[tensor_id].shape)))
            for tensor_id in kernel.outputs
        ), "replicated-output"),)

    def mapping_candidates(self, kernel, tensors):
        input_domains = []
        for tensor_id in kernel.inputs:
            rank = len(tensors[tensor_id].shape)
            row = ("row", *((None,) * (rank - 1)))
            input_domains.append((axis_placement(row), axis_placement((None,) * rank)))
        outputs = tuple(
            (tensor_id, axis_placement((None,) * len(tensors[tensor_id].shape)))
            for tensor_id in kernel.outputs
        )
        return tuple(
            KernelMappingContract(
                "axis:" + ":".join(
                    str(thaw(placement.attributes)["axis_placement"])
                    for placement in selected
                ),
                tuple(zip(kernel.inputs, selected, strict=True)),
                outputs,
                freeze({"kind": "axis-analytical"}),
            )
            for selected in product(*input_domains)
        )

    def evaluate_mapping(self, kernel, tensors, mapping, input_artifacts):
        return self.evaluate(
            kernel, tensors, dict(mapping.required_inputs), input_artifacts,
            dict(mapping.output_placements),
        )

    def evaluate(
        self, kernel, tensors, input_placements, input_artifacts,
        requested_output_placements,
    ):
        replicated = all(
            _axis_mapping(placement, len(tensors[tensor_id].shape))
            == (None,) * len(tensors[tensor_id].shape)
            for tensor_id, placement in input_placements.items()
        )
        latency = (
            self.replicated_kernel_latency_ns
            if replicated else self.sharded_kernel_latency_ns
        )
        return TransitionCost(
            True,
            latency,
            tuple(sorted(requested_output_placements.items())),
            freeze({"input_mode": "replicated" if replicated else "sharded"}),
        )

    def validate_live_state(self, tensors, placements, artifacts):
        return True
