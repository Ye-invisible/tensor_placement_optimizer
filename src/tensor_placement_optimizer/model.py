from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Mapping


JsonScalar = str | int | float | bool | None
FrozenValue = JsonScalar | tuple["FrozenValue", ...] | tuple[tuple[str, "FrozenValue"], ...]


def freeze(value: Any) -> FrozenValue:
    if isinstance(value, Mapping):
        return tuple((str(key), freeze(item)) for key, item in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported declarative value: {type(value).__name__}")


def thaw(value: FrozenValue) -> Any:
    if isinstance(value, tuple):
        if all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
               for item in value):
            return {key: thaw(item) for key, item in value}
        return [thaw(item) for item in value]
    return value


@dataclass(frozen=True)
class Placement:
    """Opaque, backend-owned tensor placement with a stable DP identity."""

    backend: str
    kind: str
    attributes: FrozenValue = ()

    @cached_property
    def _cached_hash(self) -> int:
        return hash((self.backend, self.kind, self.attributes))

    def __hash__(self) -> int:
        return self._cached_hash

    def __getstate__(self):
        # Python hashes are process-specific and must be rebuilt after unpickling.
        return {"backend": self.backend, "kind": self.kind, "attributes": self.attributes}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Placement":
        known = {"backend", "kind", "attributes"}
        if set(value) - known:
            raise ValueError(f"placement has unknown fields: {sorted(set(value) - known)}")
        return cls(str(value["backend"]), str(value["kind"]), freeze(value.get("attributes", {})))

    def to_dict(self) -> dict[str, Any]:
        return {"backend": self.backend, "kind": self.kind, "attributes": thaw(self.attributes)}


@dataclass(frozen=True)
class TensorSpec:
    id: str
    shape: tuple[tuple[str, int], ...]
    dtype: str
    role: str = "intermediate"
    attributes: FrozenValue = ()


@dataclass(frozen=True)
class KernelSpec:
    id: str
    operation: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attributes: FrozenValue = ()


@dataclass(frozen=True)
class OptimizationProblem:
    tensors: tuple[TensorSpec, ...]
    kernels: tuple[KernelSpec, ...]
    graph_inputs: tuple[str, ...]
    graph_outputs: tuple[str, ...]
    initial_placements: tuple[tuple[str, Placement], ...]
    required_output_placements: tuple[tuple[str, Placement], ...] = ()

    @property
    def tensors_by_id(self) -> dict[str, TensorSpec]:
        return {tensor.id: tensor for tensor in self.tensors}


@dataclass(frozen=True)
class PhysicalKernelCostResult:
    feasible: bool
    latency_ns: int = 0
    output_placements: tuple[tuple[str, Placement], ...] = ()
    retained_artifacts: tuple[tuple[str, object], ...] = field(
        default=(), compare=False, repr=False,
    )
    metrics: FrozenValue = ()
    diagnostics: tuple[str, ...] = ()
    evidence_digest: str = ""
    # Actual persistent input placements after the execution.  An empty value
    # keeps the v1 contract: requested inputs were materialized and retained.
    retained_input_placements: tuple[tuple[str, Placement], ...] = ()


@dataclass(frozen=True)
class PhysicalKernelDecision:
    kernel_id: str
    source_input_placements: tuple[tuple[str, Placement], ...]
    selected_input_placements: tuple[tuple[str, Placement], ...]
    output_placements: tuple[tuple[str, Placement], ...]
    latency_ns: int
    retained_input_placements: tuple[tuple[str, Placement], ...] = ()
    metrics: FrozenValue = ()
    evidence_digest: str = ""


@dataclass(frozen=True)
class TransitionCostEstimate:
    status: str
    lower_bound_ns: int | None = None
    reason: str = ""

    def __post_init__(self):
        if self.status not in {"supported", "unknown", "infeasible"}:
            raise ValueError("invalid transition estimate status")
        if self.status == "supported":
            if type(self.lower_bound_ns) is not int or self.lower_bound_ns < 0:
                raise ValueError("supported transition requires a nonnegative integer lower bound")
        elif self.lower_bound_ns is not None:
            raise ValueError("unknown/infeasible transition must omit the lower bound")


@dataclass(frozen=True)
class PhysicalOptimizationStats:
    input_combinations: int = 0
    cost_queries: int = 0
    infeasible_queries: int = 0
    feasible_results: int = 0
    merged_states: int = 0
    peak_labels: int = 0
    pruned_labels: int = 0
    bound_pruned_labels: int = 0
    constraint_pruned_labels: int = 0
    cost_cache_hits: int = 0
    transition_queries: int = 0
    transition_pruned_queries: int = 0
    transition_unknown_queries: int = 0
    transition_infeasible_queries: int = 0
    identity_queries: int = 0
    mapping_baseline_hits: int = 0
    mapping_baseline_pruned_queries: int = 0
    mapping_identity_infeasible_pruned_queries: int = 0
    domain_pruned_placements: int = 0
    memory_preflight_pruned_queries: int = 0


@dataclass(frozen=True)
class PhysicalOptimizationResult:
    total_latency_ns: int
    final_placements: tuple[tuple[str, Placement], ...]
    decisions: tuple[PhysicalKernelDecision, ...]
    stats: PhysicalOptimizationStats = field(
        default_factory=PhysicalOptimizationStats
    )
    diagnostics: tuple[str, ...] = ()
    initial_placements: tuple[tuple[str, Placement], ...] = ()

