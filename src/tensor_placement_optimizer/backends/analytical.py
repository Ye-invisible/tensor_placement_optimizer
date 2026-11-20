from __future__ import annotations

import hashlib
import json
from typing import Mapping

from ..model import KernelSpec, Placement, TensorSpec, TransitionCost, freeze, thaw


class AnalyticalCostModel:
    """Small deterministic backend used to exercise the optimizer contract."""

    def __init__(self, placements: tuple[Placement, ...]) -> None:
        if not placements:
            raise ValueError("analytical backend requires placements")
        self._placements = placements

    @property
    def identity(self) -> str:
        return "analytical-v1"

    def placements_for(self, tensor, *, kernel, output_index):
        return self._placements

    def evaluate(
        self,
        kernel: KernelSpec,
        tensors: Mapping[str, TensorSpec],
        input_placements: Mapping[str, Placement],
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

