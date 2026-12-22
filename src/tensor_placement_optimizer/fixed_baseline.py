from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .model import OptimizationProblem, PhysicalKernelCostResult, Placement
from .physical_dp import PhysicalKernelCostModel


@dataclass(frozen=True)
class FixedPlacementStep:
    kernel_id: str
    input_placements: tuple[tuple[str, Placement], ...]
    output_placements: tuple[tuple[str, Placement], ...]


@dataclass(frozen=True)
class FixedPlacementStepResult:
    kernel_id: str
    latency_ns: int
    source_placements: tuple[tuple[str, Placement], ...]
    requested_input_placements: tuple[tuple[str, Placement], ...]
    retained_input_placements: tuple[tuple[str, Placement], ...]
    output_placements: tuple[tuple[str, Placement], ...]
    evidence_digest: str = ""


@dataclass(frozen=True)
class FixedPlacementPlanResult:
    total_latency_ns: int
    final_inventory: tuple[tuple[str, Placement], ...]
    steps: tuple[FixedPlacementStepResult, ...]


def execute_fixed_placement_plan(
    problem: OptimizationProblem,
    cost_model: PhysicalKernelCostModel,
    plan: tuple[FixedPlacementStep, ...],
) -> FixedPlacementPlanResult:
    """Evaluate one manually specified placement path without any search."""
    if len(plan) != len(problem.kernels):
        raise ValueError("fixed placement plan must contain one step per kernel")
    inventory = dict(problem.initial_placements)
    artifacts: dict[str, object] = {}
    tensors = problem.tensors_by_id
    total = 0
    executed = []

    for kernel, step in zip(problem.kernels, plan, strict=True):
        if step.kernel_id != kernel.id:
            raise ValueError(
                f"fixed placement step {step.kernel_id!r} does not match {kernel.id!r}"
            )
        requested = _exact_mapping(
            step.input_placements, kernel.inputs, "input", kernel.id
        )
        required_outputs = _exact_mapping(
            step.output_placements, kernel.outputs, "output", kernel.id
        )
        if any(name not in inventory for name in kernel.inputs):
            raise ValueError(f"fixed placement plan reads unavailable input in {kernel.id!r}")
        source = {name: inventory[name] for name in kernel.inputs}
        results = cost_model.evaluate_fixed_inputs(
            kernel, tensors, inventory, artifacts, requested
        )
        candidates = tuple(
            result for result in results
            if result.feasible
            and dict(result.output_placements) == required_outputs
        )
        if not candidates:
            diagnostics = tuple(
                message for result in results for message in result.diagnostics
            )
            detail = "; ".join(dict.fromkeys(diagnostics)) or "no matching output"
            raise ValueError(
                f"fixed placement step {kernel.id!r} is infeasible: {detail}"
            )
        selected = min(candidates, key=lambda result: result.latency_ns)
        retained_inputs = (
            dict(selected.retained_input_placements)
            if selected.retained_input_placements else requested
        )
        if set(retained_inputs) != set(kernel.inputs):
            raise ValueError(
                f"fixed placement result retained invalid inputs for {kernel.id!r}"
            )
        updates = {**retained_inputs, **required_outputs}
        changed_placements = {
            name for name, placement in updates.items()
            if name in inventory and inventory[name] != placement
        }
        inventory.update(updates)
        artifacts = {
            name: artifact for name, artifact in artifacts.items()
            if name not in changed_placements
        }
        artifacts.update(dict(selected.retained_artifacts))
        total += selected.latency_ns
        executed.append(_step_result(
            kernel.id, selected, source, requested, retained_inputs,
            required_outputs,
        ))

    return FixedPlacementPlanResult(
        total,
        tuple(sorted(inventory.items())),
        tuple(executed),
    )


def _exact_mapping(rows, expected, kind, kernel_id):
    value = dict(rows)
    if len(value) != len(rows) or set(value) != set(expected):
        raise ValueError(
            f"fixed placement {kind}s must exactly match {kernel_id!r}"
        )
    return value


def _step_result(
    kernel_id: str,
    result: PhysicalKernelCostResult,
    source: Mapping[str, Placement],
    requested: Mapping[str, Placement],
    retained: Mapping[str, Placement],
    outputs: Mapping[str, Placement],
) -> FixedPlacementStepResult:
    return FixedPlacementStepResult(
        kernel_id,
        result.latency_ns,
        tuple(sorted(source.items())),
        tuple(sorted(requested.items())),
        tuple(sorted(retained.items())),
        tuple(sorted(outputs.items())),
        result.evidence_digest,
    )
