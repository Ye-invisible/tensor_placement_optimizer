from __future__ import annotations

from typing import Mapping, Protocol

from .model import (
    InputPreparationCost,
    KernelSpec,
    Placement,
    TensorSpec,
    TransitionCost,
)


class KernelCostModel(Protocol):
    """Device-specific costing under fixed placement boundary constraints."""

    @property
    def identity(self) -> str: ...

    def prepare_inputs(
        self,
        kernel: KernelSpec,
        tensors: Mapping[str, TensorSpec],
        input_placements: Mapping[str, Placement],
        input_artifacts: Mapping[str, object],
        requested_input_placements: Mapping[str, Placement],
    ) -> InputPreparationCost: ...

    def evaluate(
        self,
        kernel: KernelSpec,
        tensors: Mapping[str, TensorSpec],
        input_placements: Mapping[str, Placement],
        input_artifacts: Mapping[str, object],
        requested_output_placements: Mapping[str, Placement],
    ) -> TransitionCost: ...

    def validate_live_state(
        self,
        tensors: Mapping[str, TensorSpec],
        placements: Mapping[str, Placement],
        artifacts: Mapping[str, object],
    ) -> bool: ...

