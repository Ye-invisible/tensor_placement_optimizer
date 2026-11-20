from __future__ import annotations

from typing import Mapping, Protocol

from .model import KernelSpec, Placement, TensorSpec, TransitionCost


class KernelCostModel(Protocol):
    """Device-specific placement enumeration and constrained kernel costing."""

    @property
    def identity(self) -> str: ...

    def placements_for(
        self,
        tensor: TensorSpec,
        *,
        kernel: KernelSpec,
        output_index: int,
    ) -> tuple[Placement, ...]: ...

    def evaluate(
        self,
        kernel: KernelSpec,
        tensors: Mapping[str, TensorSpec],
        input_placements: Mapping[str, Placement],
        requested_output_placements: Mapping[str, Placement],
    ) -> TransitionCost: ...

