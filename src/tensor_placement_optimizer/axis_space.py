from __future__ import annotations

from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class AxisBinding:
    physical_axis: str
    tensor_axis: int


@dataclass(frozen=True)
class AxisPlacement:
    """Physical mesh axes bound to tensor linear axes."""

    tensor_rank: int
    bindings: tuple[AxisBinding, ...] = ()
    linearization: str = "row_major"

    def physical_axes_for(self, tensor_axis: int) -> tuple[str, ...]:
        return tuple(
            binding.physical_axis for binding in self.bindings
            if binding.tensor_axis == tensor_axis
        )


def enumerate_axis_placements(
    tensor_rank: int,
    physical_axes: tuple[str, ...],
) -> tuple[AxisPlacement, ...]:
    """Bind each physical axis to zero or one tensor linear axis.

    Multiple physical axes may bind the same tensor axis. Their ordered mesh
    coordinates are linearized according to ``AxisPlacement.linearization``.
    """
    if type(tensor_rank) is not int or tensor_rank <= 0:
        raise ValueError("tensor rank must be a positive integer")
    if (not isinstance(physical_axes, tuple)
            or any(not isinstance(axis, str) or not axis for axis in physical_axes)
            or len(set(physical_axes)) != len(physical_axes)):
        raise ValueError("physical axes must be unique nonempty names")

    placements = []
    for targets in product((None, *range(tensor_rank)), repeat=len(physical_axes)):
        bindings = tuple(
            AxisBinding(physical_axis, tensor_axis)
            for physical_axis, tensor_axis in zip(
                physical_axes, targets, strict=True
            )
            if tensor_axis is not None
        )
        placements.append(AxisPlacement(tensor_rank, bindings))
    return tuple(placements)
