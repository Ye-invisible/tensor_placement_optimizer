from __future__ import annotations

from ..domain import parse_domain_placement
from ..model import InputPreparationCost, TransitionCost, freeze, thaw


class DomainAnalyticalCostModel:
    """Deterministic reference cost model for kernel-domain DP tests."""

    identity = "domain-analytical/1"

    def prepare_inputs(
        self, kernel, tensors, input_placements, input_artifacts,
        requested_input_placements,
    ):
        options = thaw(kernel.attributes)
        conversion = int(options.get("conversion_latency_ns", 0))
        changed = tuple(
            tensor_id for tensor_id in kernel.inputs
            if input_placements[tensor_id] != requested_input_placements[tensor_id]
        )
        return InputPreparationCost(
            True,
            conversion * len(changed),
            tuple(sorted(requested_input_placements.items())),
            freeze({"converted_tensors": changed}),
            input_artifacts=tuple(sorted(input_artifacts.items())),
        )

    def evaluate(
        self, kernel, tensors, input_placements, input_artifacts,
        requested_output_placements,
    ):
        options = thaw(kernel.attributes)
        base = int(options.get("base_latency_ns", 100))
        saving = int(options.get("per_physical_axis_saving_ns", 0))
        used = {
            physical
            for placement in (*input_placements.values(),
                              *requested_output_placements.values())
            for physical, _tensor_axis in parse_domain_placement(
                placement
            )["axis_bindings"]
        }
        partial = tuple(
            (tensor_id, parsed["partial"])
            for tensor_id, placement in requested_output_placements.items()
            for parsed in (parse_domain_placement(placement),)
            if parsed["partial"]
        )
        latency = max(0, base - saving * len(used))
        return TransitionCost(
            True,
            latency,
            tuple(sorted(requested_output_placements.items())),
            freeze({"physical_axes": tuple(sorted(used)), "partial": partial}),
        )

    def validate_live_state(self, tensors, placements, artifacts):
        return True
