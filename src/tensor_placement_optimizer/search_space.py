from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol

from .model import (
    InputPlacementCandidate,
    KernelSpec,
    Placement,
    PlacementTransition,
    TensorSpec,
)


class PlacementSearchSpace(Protocol):
    """Backend-independent owner of the outer placement search space."""

    @property
    def identity(self) -> str: ...

    def transition_candidates(
        self,
        kernel: KernelSpec,
        tensors: Mapping[str, TensorSpec],
        input_placements: Mapping[str, Placement],
    ) -> tuple[PlacementTransition, ...]: ...


@dataclass(frozen=True)
class CostModelSearchSpace:
    """Compatibility wrapper for simple backends that still own candidates."""

    cost_model: object

    @property
    def identity(self) -> str:
        return f"legacy:{getattr(self.cost_model, 'identity', type(self.cost_model).__name__)}"

    def _input_candidates(self, kernel, tensors, input_placements):
        enumerate_inputs = getattr(self.cost_model, "input_candidates", None)
        if enumerate_inputs is None:
            return (InputPlacementCandidate(
                tuple(sorted(input_placements.items())), "identity",
            ),)
        return enumerate_inputs(kernel, tensors, input_placements)

    def transition_candidates(self, kernel, tensors, input_placements):
        transitions = []
        for inputs in self._input_candidates(kernel, tensors, input_placements):
            required = dict(inputs.requested_inputs)
            outputs = self.cost_model.boundary_candidates(
                kernel, tensors, required
            )
            transitions.extend(
                PlacementTransition(
                    inputs.requested_inputs,
                    output.requested_outputs,
                    output.candidate_class,
                    lower_bound_ns=output.lower_bound_ns,
                )
                for output in outputs
            )
        return tuple(transitions)
