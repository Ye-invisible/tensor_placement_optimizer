from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from .backend import KernelCostModel
from .graph_order import stable_topological_kernels
from .model import (
    BoundaryCandidate,
    InputPlacementCandidate,
    InputPreparationCost,
    KernelDecision,
    OptimizationProblem,
    OptimizationResult,
    OptimizationStats,
    Placement,
)
from .search_space import CostModelSearchSpace, PlacementSearchSpace


State = tuple[tuple[str, Placement], ...]


@dataclass(frozen=True)
class _Label:
    latency_ns: int
    state: State
    decisions: tuple[KernelDecision, ...]
    artifacts: tuple[tuple[str, object], ...] = ()


def optimize(
    problem: OptimizationProblem,
    cost_model: KernelCostModel,
    search_space: PlacementSearchSpace | None = None,
) -> OptimizationResult:
    """Run exact DP over live tensor placements for a topological kernel chain."""

    problem = replace(
        problem, kernels=stable_topological_kernels(problem)
    )
    tensors = problem.tensors_by_id
    _validate_problem(problem)
    search_space = (
        search_space
        or getattr(cost_model, "search_space", None)
        or CostModelSearchSpace(cost_model)
    )
    initial = _state(dict(problem.initial_placements))
    initial_label = _Label(0, initial, ())
    labels = {
        _state_signature(cost_model, initial, ()): initial_label
    }
    last_use = _last_use(problem)
    expanded = infeasible = merged = 0
    peak_labels = 1
    diagnostics = []

    for index, kernel in enumerate(problem.kernels):
        next_labels = {}
        for label in labels.values():
            current = dict(label.state)
            if any(tensor_id not in current for tensor_id in kernel.inputs):
                continue
            inputs = {tensor_id: current[tensor_id] for tensor_id in kernel.inputs}
            available_artifacts = dict(label.artifacts)
            input_artifacts = {
                tensor_id: available_artifacts[tensor_id]
                for tensor_id in kernel.inputs
                if tensor_id in available_artifacts
            }
            transitions = search_space.transition_candidates(
                kernel, tensors, inputs
            )
            work_items = tuple((
                InputPlacementCandidate(
                    transition.required_inputs,
                    transition.candidate_class,
                    transition.lower_bound_ns,
                ),
                BoundaryCandidate(
                    transition.produced_outputs,
                    transition.candidate_class,
                    transition.lower_bound_ns,
                ),
            ) for transition in transitions)
            for preparation, boundary in work_items:
                requested_inputs = dict(preparation.requested_inputs)
                if set(requested_inputs) != set(kernel.inputs):
                    raise ValueError(
                        f"cost model returned invalid input candidate for kernel {kernel.id!r}"
                    )
                prepare_inputs = getattr(cost_model, "prepare_inputs", None)
                prepared = (
                    prepare_inputs(
                        kernel, tensors, inputs, input_artifacts, requested_inputs
                    )
                    if prepare_inputs is not None
                    else InputPreparationCost(
                        requested_inputs == inputs,
                        input_placements=_state(inputs),
                        input_artifacts=tuple(sorted(input_artifacts.items())),
                        diagnostics=("backend does not support input conversion",)
                        if requested_inputs != inputs else (),
                    )
                )
                if not prepared.feasible:
                    infeasible += 1
                    diagnostics.extend(
                        f"{kernel.id}: {message}" for message in prepared.diagnostics
                    )
                    continue
                prepared_inputs = dict(prepared.input_placements)
                if set(prepared_inputs) != set(kernel.inputs):
                    raise ValueError(
                        f"cost model returned invalid prepared inputs for kernel {kernel.id!r}"
                    )
                prepared_artifacts = dict(prepared.input_artifacts)
                if set(prepared_artifacts) - set(kernel.inputs):
                    raise ValueError(
                        f"cost model returned invalid prepared artifacts for kernel {kernel.id!r}"
                    )
                prepared_current = {**current, **prepared_inputs}
                prepared_available_artifacts = {
                    **available_artifacts, **prepared_artifacts,
                }
                validate_live_state = getattr(cost_model, "validate_live_state", None)
                if (validate_live_state is not None
                        and not validate_live_state(
                            tensors, prepared_current, prepared_available_artifacts
                        )):
                    infeasible += 1
                    diagnostics.append(
                        f"{kernel.id}: prepared live placement state is infeasible"
                    )
                    continue
                for boundary in (boundary,):
                    expanded += 1
                    requested = dict(boundary.requested_outputs)
                    if set(requested) != set(kernel.outputs):
                        raise ValueError(
                            f"cost model returned invalid boundary candidate for kernel {kernel.id!r}"
                        )
                    result = cost_model.evaluate(
                        kernel, tensors, prepared_inputs, prepared_artifacts,
                        requested,
                    )
                    if not result.feasible:
                        infeasible += 1
                        diagnostics.extend(
                            f"{kernel.id}: {message}" for message in result.diagnostics
                        )
                        continue
                    outputs = dict(result.output_placements)
                    if set(outputs) != set(kernel.outputs):
                        raise ValueError(
                            f"cost model returned invalid outputs for kernel {kernel.id!r}"
                        )
                    updated = {**prepared_current, **outputs}
                    updated = {
                        tensor_id: placement for tensor_id, placement in updated.items()
                        if last_use.get(tensor_id, -1) > index
                        or tensor_id in problem.graph_outputs
                    }
                    state = _state(updated)
                    output_artifacts = dict(result.output_artifacts)
                    if set(output_artifacts) - set(kernel.outputs):
                        raise ValueError(
                            f"cost model returned invalid output artifacts for kernel {kernel.id!r}"
                        )
                    artifacts = {**prepared_available_artifacts, **output_artifacts}
                    artifacts = tuple(sorted(
                        (tensor_id, artifact)
                        for tensor_id, artifact in artifacts.items()
                        if tensor_id in updated
                    ))
                    if (validate_live_state is not None
                            and not validate_live_state(tensors, updated, dict(artifacts))):
                        infeasible += 1
                        diagnostics.append(
                            f"{kernel.id}: resulting live placement state is infeasible"
                        )
                        continue
                    decision = KernelDecision(
                        kernel.id,
                        _state(requested),
                        _state(outputs),
                        result.latency_ns,
                        result.metrics,
                        result.evidence_digest,
                        input_placements=_state(inputs),
                        prepared_input_placements=_state(prepared_inputs),
                        preparation_latency_ns=prepared.latency_ns,
                        preparation_metrics=prepared.metrics,
                        preparation_evidence_digest=prepared.evidence_digest,
                        mapping_contract_id=boundary.candidate_class,
                    )
                    candidate = _Label(
                        label.latency_ns + prepared.latency_ns + result.latency_ns,
                        state,
                        label.decisions + (decision,),
                        artifacts,
                    )
                    key = _state_signature(cost_model, state, artifacts)
                    previous = next_labels.get(key)
                    if previous is not None:
                        merged += 1
                    if previous is None or candidate.latency_ns < previous.latency_ns:
                        next_labels[key] = candidate
        if not next_labels:
            raise ValueError(f"no feasible transition for kernel {kernel.id!r}")
        labels = next_labels
        peak_labels = max(peak_labels, len(labels))

    required_outputs = dict(problem.required_output_placements)
    eligible = tuple(
        label for label in labels.values()
        if all(dict(label.state).get(tensor_id) == placement
               for tensor_id, placement in required_outputs.items())
    )
    if not eligible:
        raise ValueError("no final state satisfies required output placements")
    winner = min(eligible, key=lambda label: label.latency_ns)
    finals = tuple(item for item in winner.state if item[0] in problem.graph_outputs)
    return OptimizationResult(
        winner.latency_ns,
        finals,
        winner.decisions,
        OptimizationStats(expanded, infeasible, merged, peak_labels),
        tuple(dict.fromkeys(diagnostics)),
    )


def _state(value: Mapping[str, Placement]) -> State:
    return tuple(sorted(value.items()))


def _state_signature(cost_model, state: State, artifacts):
    signature = getattr(cost_model, "state_signature", None)
    return signature(dict(state), dict(artifacts)) if signature is not None else state


def _last_use(problem: OptimizationProblem) -> dict[str, int]:
    result = {tensor_id: len(problem.kernels) for tensor_id in problem.graph_outputs}
    for index, kernel in enumerate(problem.kernels):
        for tensor_id in kernel.inputs:
            result[tensor_id] = index
    return result


def _validate_problem(problem: OptimizationProblem) -> None:
    tensors = problem.tensors_by_id
    if len(tensors) != len(problem.tensors):
        raise ValueError("tensor ids must be unique")
    available = set(problem.graph_inputs)
    if set(dict(problem.initial_placements)) != available:
        raise ValueError("initial placements must exactly match graph inputs")
    required_outputs = dict(problem.required_output_placements)
    if (len(required_outputs) != len(problem.required_output_placements)
            or not set(required_outputs) <= set(problem.graph_outputs)):
        raise ValueError("required output placements must name unique graph outputs")
    for kernel in problem.kernels:
        missing = set(kernel.inputs) - available
        if missing:
            raise ValueError(f"kernel {kernel.id!r} reads unavailable tensors: {sorted(missing)}")
        if set(kernel.outputs) & available:
            raise ValueError(f"kernel {kernel.id!r} overwrites an existing tensor")
        available.update(kernel.outputs)
    if not set(problem.graph_outputs) <= available:
        raise ValueError("graph outputs are unavailable")

