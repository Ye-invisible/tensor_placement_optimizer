from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from itertools import product
from time import perf_counter
from typing import Literal, Mapping, Protocol

from .graph_order import stable_topological_kernels
from .model import (
    KernelSpec,
    OptimizationProblem,
    PhysicalKernelCostResult,
    PhysicalKernelDecision,
    PhysicalOptimizationResult,
    PhysicalOptimizationStats,
    Placement,
    TensorSpec,
    TransitionCostEstimate,
)


State = tuple[tuple[str, Placement], ...]


class PhysicalPlacementDomainProvider(Protocol):
    def placements_for(self, tensor: TensorSpec) -> tuple[Placement, ...]: ...


class PhysicalKernelCostModel(Protocol):
    def evaluate_fixed_inputs(
        self,
        kernel: KernelSpec,
        tensors: Mapping[str, TensorSpec],
        current_inventory: Mapping[str, Placement],
        current_artifacts: Mapping[str, object],
        selected_input_placements: Mapping[str, Placement],
    ) -> tuple[PhysicalKernelCostResult, ...]: ...


@dataclass(frozen=True)
class _PathNode:
    decision: PhysicalKernelDecision
    previous: _PathNode | None = None


@dataclass(frozen=True)
class _Label:
    latency_ns: int
    state: State
    path: _PathNode | None
    artifacts: tuple[tuple[str, object], ...] = ()
    initial_placements: State = ()


class NoFeasiblePath(ValueError):
    """A search exhausted its candidates without a complete path."""


@dataclass(frozen=True)
class IncumbentSearchResult:
    """A bounded incumbent followed by exact DP using the same query cache."""

    baseline: PhysicalOptimizationResult | None
    result: PhysicalOptimizationResult
    cache_entries: int
    baseline_costs: dict[str, int | None]


def semantic_inheritance(problem, operation_kinds: Mapping[str, tuple[str, ...]]):
    """Select one same-shape resident input of pure pointwise stages.

    Depth is longest producer path. Equal depths prefer the first input.
    Unknown stages, reductions and axis changes remain unconstrained.
    """
    tensors = problem.tensors_by_id
    depth = {}
    selected = {}
    for kernel in stable_topological_kernels(problem):
        kinds = operation_kinds.get(kernel.id, ())
        if kinds and all(kind in {"map", "cast"} for kind in kinds) and len(kernel.outputs) == 1:
            def shape(name):
                return tuple(size for _, size in tensors[name].shape)
            candidates = [x for x in kernel.inputs
                          if x in depth and shape(x) == shape(kernel.outputs[0])]
            if candidates:
                selected[kernel.id] = max(candidates, key=depth.get)
        level = 1 + max((depth.get(x, 0) for x in kernel.inputs), default=0)
        depth.update(dict.fromkeys(kernel.outputs, level))
    return selected


def optimize_physical_placements(
    problem: OptimizationProblem,
    domains: PhysicalPlacementDomainProvider,
    cost_model: PhysicalKernelCostModel,
    *,
    max_labels_per_stage: int | None = None,
    upper_bound_ns: int | None = None,
    cost_cache_size: int = 0,
    transition_preselection: bool = False,
    mapping_baseline_pruning: bool = False,
    transition_alpha: float = 1.0,
    layer_statistics: list[dict[str, object]] | None = None,
    initial_input_policy: str = "dram",
    inherit_only: bool = False,
    kernel_groups: tuple[int, ...] | None = None,
    semantic_kinds: Mapping[str, tuple[str, ...]] | None = None,
    query_cache: OrderedDict | None = None,
) -> PhysicalOptimizationResult:
    """Layered DP over per-tensor physical input placement domains.

    Beam limits and mapping-baseline pruning are heuristic. A locally
    more expensive placement can avoid a later conversion.

    Optional layer_statistics receives completed and interrupted layer records.
    Query caching is opt-in and requires a backend-owned equivalence key.
    Transition preselection evaluates all identity requests first. Optional
    Mapping-baseline pruning compares the no-conversion mapping cost for the
    current input group with an overlap-adjusted conversion lower bound plus
    the cached mapping cost for the requested input group before the full XPU
    request. ``transition_alpha`` is the conversion fraction assumed to remain
    on the critical path (1.0 means no overlap adjustment). It requires
    the backend to preserve mapping cost and produced state for equal requested
    input groups.

    Graph inputs enter the live inventory only at their first consuming kernel.
    ``dram`` introduces each such input in its declared initial placement;
    ``preplaced`` chooses that placement then, with zero preparation cost.
    Later requests retain normal conversion costs and custody.  Consequently,
    inputs used by a later segment neither consume capacity nor multiply the
    state space of an earlier segment.
    """
    if initial_input_policy not in {"dram", "preplaced"}:
        raise ValueError("initial_input_policy must be dram or preplaced")
    if type(cost_cache_size) is not int or cost_cache_size < 0:
        raise ValueError("cost_cache_size must be a nonnegative integer")
    if query_cache is not None and not isinstance(query_cache, OrderedDict):
        raise ValueError("query_cache must be an OrderedDict")
    if query_cache is not None and not cost_cache_size:
        raise ValueError("query_cache requires a positive cost_cache_size")
    if (max_labels_per_stage is not None
            and (type(max_labels_per_stage) is not int
                 or max_labels_per_stage <= 0)):
        raise ValueError("max_labels_per_stage must be a positive integer")
    if (upper_bound_ns is not None
            and (type(upper_bound_ns) is not int or upper_bound_ns < 0)):
        raise ValueError("upper_bound_ns must be a nonnegative integer")
    if mapping_baseline_pruning and not transition_preselection:
        raise ValueError(
            "mapping_baseline_pruning requires transition_preselection"
        )
    if (isinstance(transition_alpha, bool)
            or not isinstance(transition_alpha, (int, float))
            or not 0.0 <= transition_alpha <= 1.0):
        raise ValueError("transition_alpha must be a number in [0, 1]")
    transition_alpha = float(transition_alpha)
    problem = replace(
        problem, kernels=stable_topological_kernels(problem)
    )
    tensors = problem.tensors_by_id
    _validate_problem(problem)
    filter_domain = getattr(cost_model, "supported_placements_for", None)
    raw_domain_cache = {
        tensor.id: tuple(dict.fromkeys(domains.placements_for(tensor)))
        for tensor in problem.tensors
    }
    domain_cache = {
        tensor.id: (
            tuple(dict.fromkeys(filter_domain(tensor, raw_domain_cache[tensor.id])))
            if filter_domain is not None else raw_domain_cache[tensor.id]
        )
        for tensor in problem.tensors
    }
    if any(
            not set(domain_cache[tensor_id]) <= set(raw_domain_cache[tensor_id])
            for tensor_id in domain_cache):
        raise ValueError("cost model expanded a physical placement domain")
    domain_pruned = sum(
        len(raw_domain_cache[tensor_id]) - len(domain)
        for tensor_id, domain in domain_cache.items()
    )
    empty = tuple(name for name, domain in domain_cache.items() if not domain)
    if empty:
        raise ValueError(f"empty physical placement domain: {empty}")
    declared_initial = dict(problem.initial_placements)
    for tensor_id, placement in declared_initial.items():
        if initial_input_policy == "dram" and placement not in domain_cache[tensor_id]:
            raise ValueError(
                f"initial placement for {tensor_id!r} is outside its domain"
            )
    validate_domain_state = getattr(domains, "validate_live_state", None)
    validate_state = getattr(cost_model, "validate_live_state", None)
    # An empty block has no entry boundary at which to introduce its inputs;
    # preserve the declared inventory so an input that is also an output keeps
    # its placement.
    initial_states = (_state(declared_initial),) if not problem.kernels else ((),)
    labels = {}
    for state in initial_states:
        if initial_input_policy == "preplaced":
            inventory = dict(state)
            if validate_domain_state is not None and not validate_domain_state(tensors, inventory):
                continue
            if validate_state is not None and not validate_state(tensors, inventory, {}):
                continue
        labels[_state_key(cost_model, state, ())] = _Label(
            0, state, None, initial_placements=()
        )
    if not labels:
        raise ValueError("no feasible initial inventory")
    last_use = _last_use(problem)
    last_consumer = _last_consumer(problem)
    required_outputs = dict(problem.required_output_placements)
    domain_sets = {name: frozenset(values) for name, values in domain_cache.items()}
    constrained_evaluate = getattr(cost_model, "evaluate_constrained_inputs", None)
    preflight_inputs = getattr(cost_model, "preflight_inputs", None)
    preflight_transition = getattr(cost_model, "preflight_transition", None)
    reusable_rejection = getattr(cost_model, "reusable_input_rejection", None)
    query_key = getattr(cost_model, "query_cache_key", None)
    estimate_transition = getattr(cost_model, "estimate_transition", None)
    preselect = transition_preselection and estimate_transition is not None
    transition_queries = transition_pruned = transition_unknown = transition_infeasible = 0
    identity_queries = 0
    mapping_baseline_hits = mapping_baseline_pruned = 0
    mapping_identity_infeasible_pruned = 0
    cache_hits = 0
    input_combinations = cost_queries = infeasible = feasible = merged = pruned = 0
    peak_labels = len(labels)
    bound_pruned = constraint_pruned = 0
    diagnostics = []
    returned_candidates = capacity_pruned = custody_pruned = 0
    memory_preflight_pruned = 0
    update_artifacts = getattr(cost_model, "update_artifacts", None)
    if kernel_groups is not None and len(kernel_groups) != len(problem.kernels):
        raise ValueError("Expected one group per kernel")
    if semantic_kinds is not None and (inherit_only or kernel_groups is not None):
        raise ValueError("Choose only one inheritance policy")
    semantic_inputs = semantic_inheritance(problem, semantic_kinds) if semantic_kinds else {}
    producer_groups = {}
    for index, kernel in enumerate(problem.kernels):
        inherit = frozenset()
        if kernel.id in semantic_inputs:
            inherit = frozenset((semantic_inputs[kernel.id],))
        elif inherit_only:
            inherit = frozenset(kernel.inputs)
        elif kernel_groups is not None:
            group = kernel_groups[index]
            inherit = frozenset(t for t in kernel.inputs if producer_groups.get(t) == group)
            producer_groups.update(dict.fromkeys(kernel.outputs, group))
        projected_rejections = OrderedDict()
        projected_hits = 0
        skipped_bound = skipped_contract = 0
        layer_started = perf_counter()
        evaluation_seconds = 0.0
        transition_seconds = 0.0
        next_labels = {}
        states_before_beam = 0
        completed = False
        entry_states = len(labels)
        live_before = (
            sorted({name for label in labels.values() for name, _ in label.state})
            if layer_statistics is not None else []
        )
        counts_before = (
            input_combinations, cost_queries, cache_hits, returned_candidates,
            feasible, infeasible, bound_pruned, constraint_pruned,
            capacity_pruned, custody_pruned, merged, pruned,
            transition_queries, transition_pruned, transition_unknown,
            transition_infeasible, identity_queries,
            mapping_baseline_hits, mapping_baseline_pruned,
            mapping_identity_infeasible_pruned,
            memory_preflight_pruned,
        )
        try:
            layer_query_cache = query_cache if query_cache is not None else OrderedDict()
            identity_mapping_baselines: dict[State, int] = {}
            identity_mapping_feasibility: dict[State, bool] = {}
            frozen_outputs = {
                name: required_outputs[name] for name in kernel.outputs
                if name in required_outputs and last_consumer.get(name, -1) <= index
            }
            input_domains = tuple(domain_cache[tensor_id] for tensor_id in kernel.inputs)
            for label, current, selected, identity, arriving in _layer_requests(
                labels, kernel, input_domains, preselect, inherit=inherit,
                graph_inputs=frozenset(problem.graph_inputs),
                declared_initial=declared_initial,
                preplaced=initial_input_policy == "preplaced",
            ):
                if upper_bound_ns is not None and label.latency_ns > upper_bound_ns:
                    bound_pruned += 1
                    skipped_bound += 1
                    continue
                source_inputs = {name: current[name] for name in kernel.inputs}
                artifacts = dict(label.artifacts)
                input_combinations += 1
                if preflight_inputs is not None:
                    reason = preflight_inputs(kernel, tensors, selected)
                    if reason is not None:
                        constraint_pruned += 1
                        skipped_contract += 1
                        diagnostics.append(
                            f"{kernel.id}: XPU public-contract preflight: {reason}"
                        )
                        continue
                if preflight_transition is not None:
                    reason = preflight_transition(
                        kernel, tensors, current, artifacts, selected
                    )
                    if reason is not None:
                        constraint_pruned += 1
                        memory_preflight_pruned += 1
                        diagnostics.append(
                            f"{kernel.id}: capacity preflight: {reason}"
                        )
                        continue
                if preselect:
                    if identity:
                        identity_queries += 1
                    else:
                        requested_group = _state(selected)
                        if (mapping_baseline_pruning
                                and identity_mapping_feasibility.get(
                                    requested_group
                                ) is False):
                            mapping_identity_infeasible_pruned += 1
                            continue
                        transition_queries += 1
                        estimate_started = perf_counter()
                        try:
                            estimate = estimate_transition(kernel, tensors, current, artifacts, selected)
                        finally:
                            transition_seconds += perf_counter() - estimate_started
                        if not isinstance(estimate, TransitionCostEstimate):
                            raise ValueError("cost model returned invalid transition estimate")
                        if estimate.status == "infeasible":
                            transition_infeasible += 1
                            continue
                        if estimate.status == "unknown":
                            transition_unknown += 1
                        elif (upper_bound_ns is not None
                              and label.latency_ns + estimate.lower_bound_ns > upper_bound_ns):
                            transition_pruned += 1
                            continue
                        source_baseline = identity_mapping_baselines.get(
                            _state(source_inputs)
                        )
                        requested_baseline = identity_mapping_baselines.get(
                            requested_group
                        )
                        if (estimate.status == "supported"
                                and source_baseline is not None
                                and requested_baseline is not None):
                            mapping_baseline_hits += 1
                            if (mapping_baseline_pruning
                                    and (transition_alpha * estimate.lower_bound_ns
                                         + requested_baseline
                                         > source_baseline)):
                                mapping_baseline_pruned += 1
                                continue
                # Stage-local only. Successful frontiers retain the complete
                # inventory key because they can return side tensor artifacts.
                projection = None
                if reusable_rejection is not None and cost_cache_size and not frozen_outputs:
                    projection = (_state(source_inputs), _state(selected))
                key = None
                if query_key is not None and cost_cache_size:
                    key = (
                        kernel.id,
                        _state(frozen_outputs),
                        query_key(kernel, current, artifacts, selected),
                    )
                if projection is not None and projection in projected_rejections:
                    results = projected_rejections[projection]
                    projected_rejections.move_to_end(projection)
                    projected_hits += 1
                    cache_hits += 1
                elif key is not None and key in layer_query_cache:
                    results = layer_query_cache[key]
                    layer_query_cache.move_to_end(key)
                    cache_hits += 1
                else:
                    cost_queries += 1
                    query_started = perf_counter()
                    try:
                        if frozen_outputs and constrained_evaluate is not None:
                            results = constrained_evaluate(
                                kernel, tensors, current, artifacts, selected, frozen_outputs
                            )
                        else:
                            results = cost_model.evaluate_fixed_inputs(
                                kernel, tensors, current, artifacts, selected
                            )
                    finally:
                        evaluation_seconds += perf_counter() - query_started
                    if projection is not None and reusable_rejection(results):
                        projected_rejections[projection] = results
                        if len(projected_rejections) > cost_cache_size:
                            projected_rejections.popitem(last=False)
                    returned_candidates += len(results) if isinstance(results, tuple) else 0
                    if (key is not None and isinstance(results, tuple)
                            and any(result.feasible for result in results)):
                        layer_query_cache[key] = results
                        if len(layer_query_cache) > cost_cache_size:
                            layer_query_cache.popitem(last=False)
                if not isinstance(results, tuple) or not results:
                    raise ValueError(
                        "cost model must return a nonempty tuple of results"
                    )
                for result in results:
                    if identity:
                        input_group = _state(selected)
                        identity_mapping_feasibility[input_group] = (
                            identity_mapping_feasibility.get(input_group, False)
                            or result.feasible
                        )
                    if not result.feasible:
                        infeasible += 1
                        diagnostics.extend(
                            f"{kernel.id}: {message}"
                            for message in result.diagnostics
                        )
                        continue
                    feasible += 1
                    if type(result.latency_ns) is not int or result.latency_ns < 0:
                        raise ValueError("cost model returned invalid latency")
                    candidate_latency = label.latency_ns + result.latency_ns
                    if upper_bound_ns is not None and candidate_latency > upper_bound_ns:
                        bound_pruned += 1
                        continue
                    outputs = dict(result.output_placements)
                    if set(outputs) != set(kernel.outputs):
                        raise ValueError(
                            f"cost model returned invalid outputs for {kernel.id!r}"
                        )
                    if any(
                        placement not in domain_sets[tensor_id]
                        for tensor_id, placement in outputs.items()
                    ):
                        raise ValueError(
                            f"cost model returned output outside physical domain for {kernel.id!r}"
                        )
                    retained_inputs = (
                        dict(result.retained_input_placements)
                        if result.retained_input_placements else selected
                    )
                    if set(retained_inputs) != set(kernel.inputs):
                        raise ValueError(
                            "cost model retained inputs must exactly match "
                            f"the inputs of {kernel.id!r}"
                        )
                    if any(
                        placement not in domain_sets[tensor_id]
                        for tensor_id, placement in retained_inputs.items()
                    ):
                        raise ValueError(
                            "cost model returned retained input outside physical "
                            f"domain for {kernel.id!r}"
                        )
                    updated = {**current, **retained_inputs, **outputs}
                    updated = {
                        tensor_id: placement
                        for tensor_id, placement in updated.items()
                        if last_use.get(tensor_id, -1) > index
                        or tensor_id in problem.graph_outputs
                    }
                    retained = dict(result.retained_artifacts)
                    changed_placements = {
                        tensor_id for tensor_id, placement in updated.items()
                        if tensor_id in current
                        and current[tensor_id] != placement
                    }
                    if update_artifacts is None:
                        next_artifacts = {
                            tensor_id: artifact
                            for tensor_id, artifact in artifacts.items()
                            if tensor_id not in changed_placements
                        }
                        next_artifacts.update(retained)
                        next_artifacts = {
                            tensor_id: artifact
                            for tensor_id, artifact in next_artifacts.items()
                            if tensor_id in updated
                        }
                    else:
                        next_artifacts = update_artifacts(
                            tensors=tensors,
                            live_placements=updated,
                            previous_artifacts=artifacts,
                            result_artifacts=retained,
                            changed_placements=changed_placements,
                        )
                    updated_artifacts = tuple(sorted(next_artifacts.items()))
                    state = _state(updated)
                    if (validate_domain_state is not None
                            and not validate_domain_state(tensors, updated)):
                        infeasible += 1
                        capacity_pruned += 1
                        diagnostics.append(
                            f"{kernel.id}: resulting placement exceeds capacity"
                        )
                        continue
                    if (validate_state is not None
                            and not validate_state(
                                tensors, updated, dict(updated_artifacts)
                            )):
                        infeasible += 1
                        custody_pruned += 1
                        diagnostics.append(
                            f"{kernel.id}: resulting physical state is infeasible"
                        )
                        continue
                    if _violates_frozen_required_output(
                        required=required_outputs,
                        placements=updated,
                        last_consumer=last_consumer,
                        kernel_index=index,
                    ):
                        constraint_pruned += 1
                        continue
                    if identity:
                        input_group = _state(selected)
                        previous_baseline = identity_mapping_baselines.get(input_group)
                        if (previous_baseline is None
                                or result.latency_ns < previous_baseline):
                            identity_mapping_baselines[input_group] = result.latency_ns
                    if preselect and index == len(problem.kernels) - 1:
                        if upper_bound_ns is None or candidate_latency < upper_bound_ns:
                            upper_bound_ns = candidate_latency
                    key = _state_key(cost_model, state, updated_artifacts)
                    previous = next_labels.get(key)
                    if previous is not None:
                        merged += 1
                        if candidate_latency >= previous.latency_ns:
                            continue
                    decision = PhysicalKernelDecision(
                        kernel.id,
                        _state(source_inputs),
                        _state(selected),
                        _state(outputs),
                        result.latency_ns,
                        _state(retained_inputs),
                        result.metrics,
                        result.evidence_digest,
                    )
                    next_labels[key] = _Label(
                        candidate_latency, state,
                        _PathNode(decision, label.path), updated_artifacts,
                        _state({
                            **dict(label.initial_placements),
                            **{
                                name: selected[name] if initial_input_policy == "preplaced"
                                else declared_initial[name]
                                for name in arriving
                            },
                        }),
                    )
            if not next_labels:
                recent = tuple(dict.fromkeys(diagnostics[-8:]))
                detail = f": {'; '.join(recent)}" if recent else ""
                raise NoFeasiblePath(
                    f"no feasible physical transition for {kernel.id!r}{detail}"
                )
            states_before_beam = len(next_labels)
            if (max_labels_per_stage is not None
                    and len(next_labels) > max_labels_per_stage):
                ordered = sorted(
                    next_labels.items(),
                    key=lambda item: (item[1].latency_ns, repr(item[0])),
                )
                pruned += len(ordered) - max_labels_per_stage
                next_labels = dict(ordered[:max_labels_per_stage])
            labels = next_labels
            peak_labels = max(peak_labels, len(labels))
            completed = True
        finally:
            if layer_statistics is not None:
                elapsed = perf_counter() - layer_started
                counts_after = (
                    input_combinations, cost_queries, cache_hits, returned_candidates,
                    feasible, infeasible, bound_pruned, constraint_pruned,
                    capacity_pruned, custody_pruned, merged, pruned,
                    transition_queries, transition_pruned, transition_unknown,
                    transition_infeasible, identity_queries,
                    mapping_baseline_hits, mapping_baseline_pruned,
                    mapping_identity_infeasible_pruned,
                    memory_preflight_pruned,
                )
                counter_names = (
                    "input_combinations", "cost_queries", "cache_hits", "returned_candidates",
                    "feasible", "infeasible", "bound_pruned", "constraint_pruned",
                    "capacity_pruned", "custody_pruned", "merged", "pruned",
                    "transition_queries", "transition_pruned", "transition_unknown",
                    "transition_infeasible", "identity_queries",
                    "mapping_baseline_hits", "mapping_baseline_pruned",
                    "mapping_identity_infeasible_pruned",
                    "memory_preflight_pruned",
                )
                deltas = tuple(after - before for before, after
                               in zip(counts_before, counts_after, strict=True))
                layer_statistics.append({
                    "kernel_id": kernel.id,
                    "completed": completed,
                    "projected_cache_hits": projected_hits,
                    "request_bound_pruned": skipped_bound,
                    "contract_preflight_pruned": skipped_contract,
                    "domain_sizes": [len(d) for d in input_domains],
                    "inherited_inputs": sorted(inherit),
                    "live_before": live_before,
                    "live_after": sorted({name for label in next_labels.values() for name, _ in label.state}),
                    "entry_states": entry_states,
                    "states_before_beam": states_before_beam if completed else len(next_labels),
                    "retained_states": len(next_labels),
                    "elapsed_seconds": elapsed,
                    "evaluation_seconds": evaluation_seconds,
                    "transition_seconds": transition_seconds,
                    "complete_path_upper_bound_ns": upper_bound_ns,
                    "transition_alpha": transition_alpha,
                    "state_processing_seconds": max(0.0, elapsed - evaluation_seconds - transition_seconds),
                    **dict(zip(counter_names, deltas, strict=True)),
                })

    eligible = tuple(
        label for label in labels.values()
        if all(dict(label.state).get(name) == placement
               for name, placement in required_outputs.items())
    )
    if not eligible:
        raise NoFeasiblePath("no final state satisfies required output placements")
    winner = min(eligible, key=lambda label: label.latency_ns)
    finals = tuple(
        item for item in winner.state if item[0] in problem.graph_outputs
    )
    decisions = []
    path = winner.path
    while path is not None:
        decisions.append(path.decision)
        path = path.previous
    decisions.reverse()
    return PhysicalOptimizationResult(
        winner.latency_ns,
        finals,
        tuple(decisions),
        PhysicalOptimizationStats(
            input_combinations, cost_queries, infeasible, feasible, merged,
            peak_labels, pruned, bound_pruned, constraint_pruned,
            cache_hits, transition_queries, transition_pruned, transition_unknown,
            transition_infeasible, identity_queries,
            mapping_baseline_hits, mapping_baseline_pruned,
            mapping_identity_infeasible_pruned,
            domain_pruned, memory_preflight_pruned,
        ),
        tuple(dict.fromkeys(diagnostics)),
        winner.initial_placements,
    )


def optimize_with_beam_incumbent(
    problem: OptimizationProblem,
    domains: PhysicalPlacementDomainProvider,
    cost_model: PhysicalKernelCostModel,
    *,
    baseline_layers: dict[str, list] | None = None,
    baseline_beam_width: int | None | Literal["combined"] = "combined",
    inherit_only: bool = False,
    cost_cache_size: int = 4096,
    upper_bound_ns: int | None = None,
    transition_preselection: bool = False,
    mapping_baseline_pruning: bool = False,
    transition_alpha: float = 1.0,
    initial_input_policy: str = "dram",
    kernel_groups: tuple[int, ...] | None = None,
    semantic_kinds: Mapping[str, tuple[str, ...]] | None = None,
    layer_statistics: list[dict[str, object]] | None = None,
) -> IncumbentSearchResult:
    """Share one cache across the feasible-plan searches and unbounded-width DP."""
    combined = baseline_beam_width == "combined"
    if not combined and baseline_beam_width is not None and (
        type(baseline_beam_width) is not int or baseline_beam_width <= 0
    ):
        raise ValueError("baseline_beam_width must be a positive integer")
    cache = OrderedDict()
    common = dict(cost_cache_size=cost_cache_size, query_cache=cache,
                  transition_preselection=transition_preselection,
                  mapping_baseline_pruning=mapping_baseline_pruning,
                  transition_alpha=transition_alpha, initial_input_policy=initial_input_policy)
    candidates = []
    costs = {}
    for width in ((None, 4) if combined else (baseline_beam_width,)):
        name = "full-inherit" if width is None else f"beam-{width}"
        try:
            plan = optimize_physical_placements(
                problem, domains, cost_model, max_labels_per_stage=width,
                layer_statistics=baseline_layers.setdefault(name, []) if baseline_layers is not None else None,
                inherit_only=inherit_only or width is None,
                semantic_kinds=semantic_kinds if width is not None else None,
                kernel_groups=kernel_groups, **common)
        except NoFeasiblePath:
            costs[name] = None
            continue
        costs[name] = plan.total_latency_ns
        candidates.append(plan)
    baseline = min(candidates, key=lambda plan: plan.total_latency_ns, default=None)
    if baseline is not None:
        if upper_bound_ns is None or upper_bound_ns > baseline.total_latency_ns:
            upper_bound_ns = baseline.total_latency_ns
    result = optimize_physical_placements(
        problem, domains, cost_model, upper_bound_ns=upper_bound_ns,
        layer_statistics=layer_statistics, semantic_kinds=semantic_kinds, inherit_only=inherit_only,
        kernel_groups=kernel_groups, **common)
    return IncumbentSearchResult(baseline, result, len(cache), costs)


def _layer_requests(
    labels, kernel, input_domains, identity_first, *, graph_inputs,
    declared_initial, preplaced, inherit=frozenset(),
):
    """Yield requests after lazily introducing graph inputs at first use.

    A newly arriving preplaced input is born directly in each candidate
    placement, so all of its first-use requests are identity requests.  A
    newly arriving fixed input is born in its declared placement and may then
    be converted like any other live tensor.
    """
    for identity_pass in ((True, False) if identity_first else (False,)):
        for label in labels.values():
            stored = dict(label.state)
            arriving = frozenset(name for name in kernel.inputs if name not in stored)
            if not arriving <= graph_inputs:
                continue
            current = dict(stored)
            requested_domains = []
            for name, domain in zip(kernel.inputs, input_domains, strict=True):
                if name not in arriving:
                    current[name] = stored[name]
                    requested_domains.append((stored[name],) if name in inherit else domain)
                elif preplaced:
                    requested_domains.append(domain)
                else:
                    current[name] = declared_initial[name]
                    requested_domains.append(domain)
            # Generate only matching tuples in the identity pass. Free roots
            # can start anywhere, but resident inputs must keep their position.
            if identity_pass:
                requested_domains = [
                    domain if name not in current else
                    ((current[name],) if current[name] in domain else ())
                    for name, domain in zip(kernel.inputs, requested_domains, strict=True)
                ]
            elif identity_first and all(
                name not in current or domain == (current[name],)
                for name, domain in zip(kernel.inputs, requested_domains, strict=True)
            ):
                continue
            for values in product(*requested_domains):
                # For a free first-use input its selected placement is also its
                # source placement.  For all other inputs, identity means no
                # placement conversion from the live inventory.
                selected = dict(zip(kernel.inputs, values, strict=True))
                request_current = dict(current)
                if preplaced:
                    request_current.update({name: selected[name] for name in arriving})
                is_identity = all(
                    request_current[name] == selected[name] for name in kernel.inputs
                )
                if identity_pass:
                    if is_identity:
                        yield label, request_current, selected, True, arriving
                elif not identity_first or not is_identity:
                    yield label, request_current, selected, is_identity, arriving


def _state(value: Mapping[str, Placement]) -> State:
    return tuple(sorted(value.items()))


def _state_key(cost_model, placements, artifacts):
    signature = getattr(cost_model, "state_signature", None)
    if signature is not None:
        return signature(dict(placements), dict(artifacts))
    if artifacts:
        raise ValueError(
            "cost model with opaque artifacts must provide state_signature"
        )
    return placements


def _last_use(problem: OptimizationProblem) -> dict[str, int]:
    result = {tensor_id: len(problem.kernels) for tensor_id in problem.graph_outputs}
    for index, kernel in enumerate(problem.kernels):
        for tensor_id in kernel.inputs:
            result[tensor_id] = index
    return result


def _last_consumer(problem: OptimizationProblem) -> dict[str, int]:
    result = {}
    for index, kernel in enumerate(problem.kernels):
        for tensor_id in kernel.inputs:
            result[tensor_id] = index
    return result


def _violates_frozen_required_output(
    *, required, placements, last_consumer, kernel_index,
) -> bool:
    return any(
        tensor_id in placements
        and last_consumer.get(tensor_id, -1) <= kernel_index
        and placements[tensor_id] != placement
        for tensor_id, placement in required.items()
    )


def _validate_problem(problem: OptimizationProblem) -> None:
    tensors = problem.tensors_by_id
    if len(tensors) != len(problem.tensors):
        raise ValueError("tensor ids must be unique")
    available = set(problem.graph_inputs)
    if set(dict(problem.initial_placements)) != available:
        raise ValueError("initial placements must exactly match graph inputs")
    if not available <= set(tensors):
        raise ValueError("graph inputs must name declared tensors")
    required = dict(problem.required_output_placements)
    if (len(required) != len(problem.required_output_placements)
            or not set(required) <= set(problem.graph_outputs)):
        raise ValueError("required output placements must name graph outputs")
    for kernel in problem.kernels:
        if set(kernel.inputs) - available:
            raise ValueError(f"kernel {kernel.id!r} reads unavailable tensors")
        if set(kernel.outputs) & available:
            raise ValueError(f"kernel {kernel.id!r} overwrites a tensor")
        if set(kernel.outputs) - set(tensors):
            raise ValueError(f"kernel {kernel.id!r} produces undeclared tensors")
        available.update(kernel.outputs)
    if not set(problem.graph_outputs) <= available:
        raise ValueError("graph outputs are unavailable")
