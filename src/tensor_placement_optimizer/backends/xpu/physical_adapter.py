from __future__ import annotations

from dataclasses import dataclass

from ...model import PhysicalKernelCostResult, Placement, freeze, thaw
from ...physical_domain import EnumeratedPhysicalPlacementDomainProvider
from .cost_model import XpuBackendConfig, XpuCostModel
from .evaluator import XpuBoundaryArtifact, evaluate_dram_transition
from .placement import (
    dram_placement,
    rsram_mesh_placement,
    rsram_core0_placement,
    rsram_core_sharded_placement,
)


@dataclass(frozen=True)
class _EncodedPlacement:
    physical: Placement
    xpu: Placement
    placement_class: str


class XpuPhysicalCostModel:
    """Adapt XPU stage programs to the backend-neutral physical DP contract."""

    def __init__(
        self,
        config: XpuBackendConfig,
        segments: tuple[object, ...],
        placement_domains: EnumeratedPhysicalPlacementDomainProvider,
    ) -> None:
        base = XpuCostModel(config)
        self.config = config
        self._segments = segments
        self._domains = placement_domains
        self._extensions = base._extensions
        self._capacity_owner = base
        self._cache = {}

    @property
    def identity(self) -> str:
        return self._capacity_owner.identity + "-physical-regions/1"

    def for_placement_domains(self, placement_domains):
        """Create an equivalent evaluator over an experiment-specific domain."""
        return type(self)(self.config, self._segments, placement_domains)

    def evaluate_fixed_inputs(
        self, kernel, tensors, current_inventory, current_artifacts,
        selected_input_placements,
    ):
        return self._evaluate(
            kernel, tensors, current_inventory, current_artifacts,
            selected_input_placements,
        )

    def evaluate_inventory(
        self, kernel, tensors, current_inventory, current_artifacts,
    ):
        """Let XPU choose all kernel-local delivery from persistent inputs."""
        return self._evaluate(
            kernel, tensors, current_inventory, current_artifacts,
            {name: current_inventory[name] for name in kernel.inputs},
        )

    def _evaluate(
        self, kernel, tensors, current_inventory, current_artifacts,
        selected_input_placements,
    ):
        """Jointly price current custody, requested input delivery, and compute."""
        try:
            segment_index = dict(kernel.attributes)["segment_index"]
            semantic = self._segments[segment_index]
            encoded_sources = {
                tensor_id: self._encode(
                    current_inventory[tensor_id], tensors[tensor_id]
                )
                for tensor_id in kernel.inputs
            }
            encoded_inputs = {
                tensor_id: self._encode(
                    selected_input_placements[tensor_id], tensors[tensor_id]
                )
                for tensor_id in kernel.inputs
            }
        except (KeyError, TypeError, ValueError) as exc:
            return (PhysicalKernelCostResult(
                False, diagnostics=(f"unsupported input placement: {exc}",)
            ),)

        input_artifacts = {
            tensor_id: current_artifacts[tensor_id]
            for tensor_id in kernel.inputs
            if tensor_id in current_artifacts
        }
        foreign = tuple(
            tensor_id for tensor_id, artifact in input_artifacts.items()
            if not isinstance(artifact, XpuBoundaryArtifact)
        )
        if foreign:
            return (PhysicalKernelCostResult(
                False,
                diagnostics=(f"foreign XPU artifacts: {', '.join(foreign)}",),
            ),)
        mismatched = tuple(
            tensor_id for tensor_id, artifact in input_artifacts.items()
            if artifact.tensor_id != tensor_id
        )
        if mismatched:
            return (PhysicalKernelCostResult(
                False,
                diagnostics=(
                    "XPU boundary artifact tensor mismatch: "
                    + ", ".join(mismatched),
                ),
            ),)

        output_domains = tuple(
            tuple(
                encoded for placement in self._domains.placements_for(
                    tensors[tensor_id]
                )
                for encoded in (self._try_encode(
                    placement, tensors[tensor_id]
                ),)
                if encoded is not None
                and encoded.placement_class != "rsram_mesh"
            )
            for tensor_id in kernel.outputs
        )
        if any(not domain for domain in output_domains):
            return (PhysicalKernelCostResult(
                False, diagnostics=("no XPU-encodable output placement",)
            ),)

        from itertools import product

        results = []
        rejected = []
        for selected_outputs in product(*output_domains):
            physical_outputs = tuple(zip(
                kernel.outputs,
                (encoded.physical for encoded in selected_outputs),
                strict=True,
            ))
            xpu_outputs = {
                tensor_id: encoded.xpu
                for tensor_id, encoded in zip(
                    kernel.outputs, selected_outputs, strict=True
                )
            }
            key = (
                kernel,
                tuple(sorted(
                    (name, current_inventory[name]) for name in kernel.inputs
                )),
                tuple(sorted(
                    (name, selected_input_placements[name])
                    for name in kernel.inputs
                )),
                tuple(sorted(
                    (name, artifact.cache_key)
                    for name, artifact in input_artifacts.items()
                )),
                physical_outputs,
            )
            transition = self._cache.get(key)
            if transition is None:
                transition = evaluate_dram_transition(
                    extensions=self._extensions,
                    hardware_id=self.config.hardware_id,
                    scheduler=self.config.scheduler,
                    kernel=kernel,
                    tensors=tensors,
                    input_placements={
                        name: value.xpu for name, value in encoded_inputs.items()
                    },
                    source_input_placements={
                        name: value.xpu for name, value in encoded_sources.items()
                    },
                    input_artifacts=input_artifacts,
                    requested_output_placements=xpu_outputs,
                    semantic=semantic,
                )
                self._cache[key] = transition
            if not transition.feasible:
                rejected.extend(transition.diagnostics)
                continue
            retained = tuple(
                (tensor_id, artifact)
                for tensor_id, artifact in transition.output_artifacts
            )
            if (set(dict(retained)) != set(kernel.outputs)
                    or any(artifact.tensor_id != tensor_id
                           for tensor_id, artifact in retained)):
                rejected.append(
                    "XPU transition did not prove custody for every output"
                )
                continue
            results.append(PhysicalKernelCostResult(
                True,
                transition.latency_ns,
                physical_outputs,
                retained,
                freeze({
                    "adapter": self.identity,
                    "xpu_metrics": thaw(transition.metrics),
                }),
                evidence_digest=transition.evidence_digest,
                # Entry delivery is kernel-local until XPU returns explicit
                # retained custody for the requested input materialization.
                retained_input_placements=tuple(sorted(
                    (name, current_inventory[name]) for name in kernel.inputs
                )),
            ))
        if results:
            # One minimum result for each observable physical output state.
            best = {}
            for result in results:
                previous = best.get(result.output_placements)
                if previous is None or result.latency_ns < previous.latency_ns:
                    best[result.output_placements] = result
            return tuple(best.values())
        return (PhysicalKernelCostResult(
            False,
            diagnostics=tuple(dict.fromkeys(rejected)) or (
                "XPU found no feasible execution",
            ),
        ),)

    def state_signature(self, placements, artifacts):
        return (
            tuple(sorted(placements.items())),
            tuple(sorted(
                (name, artifact.cache_key)
                for name, artifact in artifacts.items()
            )),
        )

    def validate_live_state(self, tensors, placements, artifacts):
        # Physical-domain capacity was checked during enumeration. XPU
        # artifacts retain exact resident extents for distributed handoff.
        return all(
            isinstance(artifact, XpuBoundaryArtifact)
            for artifact in artifacts.values()
        )

    def _try_encode(self, placement, tensor):
        try:
            return self._encode(placement, tensor)
        except ValueError:
            return None

    @staticmethod
    def _encode(placement, tensor):
        if placement.backend != "physical" or placement.kind != "tensor":
            raise ValueError("placement is not in the physical domain")
        value = thaw(placement.attributes)
        bindings = value["axis_bindings"]
        if isinstance(bindings, dict):
            bindings = tuple(sorted(bindings.items()))
        else:
            bindings = tuple(tuple(row) for row in bindings)
        rank = len(tensor.shape)
        if (value["memory"], value["owner"], bindings) == (
            "dram", "global", (),
        ):
            return _EncodedPlacement(
                placement, dram_placement(rank), "dram"
            )
        if (value["memory"], value["owner"], bindings) == (
            "rsram", "core0", (),
        ):
            return _EncodedPlacement(
                placement, rsram_core0_placement(rank), "rsram_core0"
            )
        if value["memory"] == "rsram" and value["owner"] == "all_cores":
            logical_axes = {name: index for index, (name, _extent) in enumerate(
                tensor.shape
            )}
            if any(physical not in {"row", "col"}
                   or logical not in logical_axes
                   for physical, logical in bindings):
                raise ValueError("physical mesh binding is not declared")
            xpu = rsram_mesh_placement(
                rank,
                {physical: logical_axes[logical]
                 for physical, logical in bindings},
            )
            placement_class = (
                "rsram_core_sharded"
                if xpu == rsram_core_sharded_placement(rank, tensor_axis=0)
                else "rsram_mesh"
            )
            return _EncodedPlacement(
                placement,
                xpu,
                placement_class,
            )
        raise ValueError(
            f"physical placement is not representable by current XPU: {value}"
        )
