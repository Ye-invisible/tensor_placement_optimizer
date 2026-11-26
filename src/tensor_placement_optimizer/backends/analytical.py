from __future__ import annotations

import hashlib
import json
from itertools import product
from typing import Mapping

from ..model import (
    BoundaryCandidate, InputPlacementCandidate, InputPreparationCost, KernelSpec,
    KernelMappingContract, Placement, TensorSpec, TransitionCost, freeze, thaw,
)


class AnalyticalCostModel:
    """Small deterministic backend used to exercise the optimizer contract."""

    def __init__(self, placements: tuple[Placement, ...]) -> None:
        if not placements:
            raise ValueError("analytical backend requires placements")
        self._placements = placements

    @property
    def identity(self) -> str:
        return "analytical-v1"

    def input_candidates(self, kernel, tensors, input_placements):
        return (InputPlacementCandidate(tuple(sorted(input_placements.items())), "identity"),)

    def prepare_inputs(
        self, kernel, tensors, input_placements, input_artifacts,
        requested_input_placements,
    ):
        if requested_input_placements != input_placements:
            return InputPreparationCost(False, diagnostics=("unsupported conversion",))
        return InputPreparationCost(
            True,
            input_placements=tuple(sorted(input_placements.items())),
            input_artifacts=tuple(sorted(input_artifacts.items())),
        )

    def boundary_candidates(self, kernel, tensors, input_placements):
        return tuple(
            BoundaryCandidate(tuple(zip(kernel.outputs, choices, strict=True)), "analytical")
            for choices in product(*(self._placements for _ in kernel.outputs))
        )

    def mapping_candidates(self, kernel, tensors):
        input_domains = tuple(self._placements for _ in kernel.inputs)
        output_domains = tuple(self._placements for _ in kernel.outputs)
        return tuple(
            KernelMappingContract(
                "analytical:" + ":".join(
                    placement.kind for placement in (*inputs, *outputs)
                ),
                tuple(zip(kernel.inputs, inputs, strict=True)),
                tuple(zip(kernel.outputs, outputs, strict=True)),
                freeze({"kind": "analytical"}),
            )
            for inputs in product(*input_domains)
            for outputs in product(*output_domains)
        )

    def evaluate_mapping(self, kernel, tensors, mapping, input_artifacts):
        return self.evaluate(
            kernel,
            tensors,
            dict(mapping.required_inputs),
            input_artifacts,
            dict(mapping.output_placements),
        )

    def evaluate(
        self,
        kernel: KernelSpec,
        tensors: Mapping[str, TensorSpec],
        input_placements: Mapping[str, Placement],
        input_artifacts: Mapping[str, object],
        requested_output_placements: Mapping[str, Placement],
    ) -> TransitionCost:
        attrs = thaw(kernel.attributes)
        base = int(attrs.get("base_latency_ns", 1))
        conversion = int(attrs.get("conversion_latency_ns", 0))
        changes = sum(
            source != target
            for source in input_placements.values()
            for target in requested_output_placements.values()
        )
        latency = base + conversion * changes
        payload = {
            "backend": self.identity,
            "kernel": kernel.id,
            "inputs": {key: value.to_dict() for key, value in input_placements.items()},
            "outputs": {key: value.to_dict() for key, value in requested_output_placements.items()},
            "latency_ns": latency,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return TransitionCost(
            True,
            latency,
            tuple(sorted(requested_output_placements.items())),
            freeze({"base_latency_ns": base, "placement_changes": changes}),
            evidence_digest=digest,
        )

    def validate_live_state(self, tensors, placements, artifacts):
        return True

