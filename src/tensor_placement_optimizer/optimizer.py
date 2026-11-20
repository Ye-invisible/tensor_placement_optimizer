from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Mapping

from .backend import KernelCostModel
from .model import (
    KernelDecision,
    OptimizationProblem,
    OptimizationResult,
    OptimizationStats,
    Placement,
)


State = tuple[tuple[str, Placement], ...]


@dataclass(frozen=True)
class _Label:
    latency_ns: int
    state: State
    decisions: tuple[KernelDecision, ...]


def optimize(problem: OptimizationProblem, cost_model: KernelCostModel) -> OptimizationResult:
    """Run exact DP over live tensor placements for a topological kernel chain."""

    tensors = problem.tensors_by_id
    _validate_problem(problem)
    initial = _state(dict(problem.initial_placements))
    labels: dict[State, _Label] = {initial: _Label(0, initial, ())}
    last_use = _last_use(problem)
    expanded = infeasible = merged = 0
    peak_labels = 1

    for index, kernel in enumerate(problem.kernels):
        domains = tuple(
            cost_model.placements_for(tensors[tensor_id], kernel=kernel, output_index=slot)
            for slot, tensor_id in enumerate(kernel.outputs)
        )
        if any(not domain for domain in domains):
            raise ValueError(f"kernel {kernel.id!r} has an empty output placement domain")
        next_labels: dict[State, _Label] = {}
        for label in labels.values():
            current = dict(label.state)
            if any(tensor_id not in current for tensor_id in kernel.inputs):
                continue
            inputs = {tensor_id: current[tensor_id] for tensor_id in kernel.inputs}
            for choices in product(*domains):
                expanded += 1
                requested = dict(zip(kernel.outputs, choices, strict=True))
                result = cost_model.evaluate(kernel, tensors, inputs, requested)
                if not result.feasible:
                    infeasible += 1
                    continue
                outputs = dict(result.output_placements)
                if set(outputs) != set(kernel.outputs):
                    raise ValueError(f"cost model returned invalid outputs for kernel {kernel.id!r}")
                updated = {**current, **outputs}
                updated = {
                    tensor_id: placement for tensor_id, placement in updated.items()
                    if last_use.get(tensor_id, -1) > index or tensor_id in problem.graph_outputs
                }
                state = _state(updated)
                decision = KernelDecision(
                    kernel.id, _state(requested), _state(outputs), result.latency_ns,
                    result.metrics, result.evidence_digest,
                )
                candidate = _Label(
                    label.latency_ns + result.latency_ns,
                    state,
                    label.decisions + (decision,),
                )
                previous = next_labels.get(state)
                if previous is not None:
                    merged += 1
                if previous is None or candidate.latency_ns < previous.latency_ns:
                    next_labels[state] = candidate
        if not next_labels:
            raise ValueError(f"no feasible transition for kernel {kernel.id!r}")
        labels = next_labels
        peak_labels = max(peak_labels, len(labels))

    winner = min(labels.values(), key=lambda label: label.latency_ns)
    finals = tuple(item for item in winner.state if item[0] in problem.graph_outputs)
    return OptimizationResult(
        winner.latency_ns,
        finals,
        winner.decisions,
        OptimizationStats(expanded, infeasible, merged, peak_labels),
    )


def _state(value: Mapping[str, Placement]) -> State:
    return tuple(sorted(value.items()))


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
    for kernel in problem.kernels:
        missing = set(kernel.inputs) - available
        if missing:
            raise ValueError(f"kernel {kernel.id!r} reads unavailable tensors: {sorted(missing)}")
        if set(kernel.outputs) & available:
            raise ValueError(f"kernel {kernel.id!r} overwrites an existing tensor")
        available.update(kernel.outputs)
    if not set(problem.graph_outputs) <= available:
        raise ValueError("graph outputs are unavailable")

