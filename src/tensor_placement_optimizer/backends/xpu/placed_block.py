from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

from ...model import PhysicalKernelCostResult, Placement, TransitionCostEstimate, freeze, thaw
from ...physical_domain import EnumeratedPhysicalPlacementDomainProvider
from .config import XpuBackendConfig


@dataclass(frozen=True)
class _EncodedPlacement:
    physical: Placement
    xpu: object


def distributed_rejection(operations):
    """Necessary conditions of XPU 2.7.1 matrix and pointwise localization."""
    if any(op.kind.value == "contraction" for op in operations):
        if len(operations) != 1:
            return "distributed matrix localization requires a single contraction"
        return None
    for op in operations:
        if op.tensor_reindex is not None or op.value_slice is not None:
            return f"{op.id}: distributed pointwise cannot localize reindex or slice"
        if len({v.dtype for v in op.tensor_views}) > 1:
            return f"{op.id}: distributed pointwise requires uniform dtype"
    return None


class XpuPlacedBlockProvider:
    """Expose XPU 2.7 placed-block sessions to the physical DP."""

    def __init__(
        self,
        config: XpuBackendConfig,
        segments: tuple[object, ...],
        placement_domains: EnumeratedPhysicalPlacementDomainProvider,
    ) -> None:
        config.validate()
        self.config = config
        self._segments = segments
        self._domains = placement_domains
        self._sessions: dict[int, object] = {}
        self._capacity_lower_bound_pruned = 0
        self._domain_pruned_placements = 0
        self._backend_candidate_errors = 0
        self._filtered_inputs = 0
        self._candidate_rejections: dict[str, int] = {}
        self._install_xpu_source()

    @property
    def identity(self) -> str:
        from xpu_roofline._version import __version__

        return f"xpu-{__version__}-placed-block/1"

    def for_placement_domains(self, placement_domains):
        return type(self)(self.config, self._segments, placement_domains)

    def preflight_inputs(self, kernel, tensors, selected_input_placements):
        """Filter requested compute placements, never the source inventory."""
        try:
            targets = [self._encode(p).xpu for p in selected_input_placements.values()]
        except (KeyError, TypeError, ValueError) as exc:
            return str(exc)
        if (type(self) is XpuPlacedBlockProvider
                and any(p.owner == "all_cores" for p in targets)
                and self.identity == "xpu-2.7.1-placed-block/1"):
            segment = self._segments[dict(kernel.attributes)["segment_index"]]
            reason = distributed_rejection(segment.operations)
            if reason:
                self._filtered_inputs += 1
                return reason
        return None

    def supported_placements_for(self, tensor, candidates):
        """Keep only states representable by the public XPU placement API."""

        supported = []
        for placement in candidates:
            try:
                self._encode(placement)
            except (KeyError, TypeError, ValueError):
                self._domain_pruned_placements += 1
                continue
            supported.append(placement)
        return tuple(supported)

    def preflight_transition(
        self, kernel, tensors, current_inventory, current_artifacts, selected,
    ):
        """Reject a proven source-plus-destination capacity violation."""

        return self._capacity_lower_bound_diagnostic(
            dict(kernel.attributes)["segment_index"],
            tensors,
            current_inventory,
            current_artifacts,
            selected,
            {},
        )

    def estimate_transition(self, kernel, tensors, current_inventory, current_artifacts, selected):
        # Reject an unrepresentable TileLang placement before opening or
        # querying an XPU session.  In particular, mesh_as_line is not an
        # XPU contract synonym for FullShard(axis, axis).
        try:
            requested = {
                name: self._encode(placement).xpu
                for name, placement in selected.items()
            }
            current_encoded = {
                name: self._encode(placement).xpu
                for name, placement in current_inventory.items()
            }
        except (KeyError, TypeError, ValueError) as exc:
            return TransitionCostEstimate("infeasible", reason=str(exc))
        session = self._session(dict(kernel.attributes)["segment_index"])
        estimator = getattr(session, "estimate_transition", None)
        if estimator is None:
            return TransitionCostEstimate("unknown", reason="XPU revision has no transition estimator")
        requested.update({
            name: current_encoded[name]
            for name in session.input_views
            if name not in requested and name in current_inventory
        })
        inventory = self._source_inventory(
            session, tensors, current_inventory, current_artifacts, requested
        )
        estimate = estimator(source_inventory=inventory, requested_inputs=requested)
        # The DP uses integer ns. Rounding down preserves the lower-bound guarantee.
        bound = None
        if estimate.status == "supported":
            value = estimate.lower_bound_ns
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("XPU returned an invalid transition lower bound")
            bound = math.floor(value)
        return TransitionCostEstimate(estimate.status, bound, estimate.reason)

    def evaluate_fixed_inputs(
        self, kernel, tensors, current_inventory, current_artifacts,
        selected_input_placements,
        *, required_outputs=None,
    ):
        try:
            segment_index = dict(kernel.attributes)["segment_index"]
            session = self._session(segment_index)
            requested_inputs = {
                name: self._encode(placement).xpu
                for name, placement in selected_input_placements.items()
            }
            requested_inputs.update({
                name: self._encode(current_inventory[name]).xpu
                for name in session.input_views
                if name not in requested_inputs and name in current_inventory
            })
            source_inventory = self._source_inventory(
                session,
                tensors,
                current_inventory,
                current_artifacts,
                requested_inputs,
            )
        except (KeyError, TypeError, ValueError) as exc:
            return (PhysicalKernelCostResult(
                False, diagnostics=(f"invalid XPU placed-block request: {exc}",)
            ),)

        results = []
        rejected = []
        internal_errors = []
        # Output placement is a backend result, not a Cartesian search axis.
        # Omitting ``requested_outputs`` asks XPU for its compatible natural
        # output frontier.  DP then carries each returned placement/custody
        # state to the next segment.  This is essential for multi-output
        # blocks: requesting every output combination multiplies expensive
        # placed-block scheduling calls without representing a user choice.
        capacity_diagnostic = self._capacity_lower_bound_diagnostic(
            segment_index,
            tensors,
            current_inventory,
            current_artifacts,
            selected_input_placements,
            {},
        )
        if capacity_diagnostic is not None:
            self._capacity_lower_bound_pruned += 1
            self._record_rejection(capacity_diagnostic)
            return (PhysicalKernelCostResult(
                False, diagnostics=(capacity_diagnostic,)
            ),)
        try:
            candidate_options = {"max_candidates": None} if hasattr(session, "estimate_transition") else {}
            evaluated = session.evaluate(
                source_inventory=source_inventory,
                requested_inputs=requested_inputs,
                requested_outputs=None,
                **candidate_options,
            )
        except self._candidate_errors() as exc:
            self._record_rejection(str(exc))
            rejected.append(str(exc))
        except TimeoutError:
            raise
        except Exception as exc:
            self._backend_candidate_errors += 1
            internal_errors.append((
                "XPU placed-block evaluation failed for "
                f"kernel={kernel.id!r}, inputs={requested_inputs!r}, "
                f"outputs=natural: {type(exc).__name__}: {exc}",
                exc,
            ))
        else:
            for result in evaluated:
                if not set(kernel.outputs) <= set(result.outputs):
                    rejected.append("XPU did not return every block output")
                    continue
                try:
                    retained_inputs = tuple(sorted(
                        (
                            name,
                            self._decode_public_placement(
                                tensors[name], entry.placement
                            ),
                        )
                        for name, entry in result.retained_inputs.items()
                        if name in kernel.inputs
                    ))
                    actual_outputs = tuple(sorted(
                        (
                            name,
                            self._decode_public_placement(
                                tensors[name], entry.placement
                            ),
                        )
                        for name, entry in result.outputs.items()
                        if name in kernel.outputs
                    ))
                except (KeyError, TypeError, ValueError) as exc:
                    # A natural XPU frontier may contain a placement which is
                    # valid to XPU (for example core0) but outside the
                    # optimizer's selected domain (for example distributed).
                    # That candidate is simply not part of this DP frontier.
                    rejected.append(
                        "XPU natural result is outside optimizer placement "
                        f"domain: {exc}"
                    )
                    continue
                if required_outputs and any(
                    dict(actual_outputs).get(name) != placement
                    for name, placement in required_outputs.items()
                ):
                    rejected.append(
                        "XPU natural output does not satisfy required placement"
                    )
                    continue
                output_artifacts = tuple(sorted(result.next_inventory.items()))
                results.append(PhysicalKernelCostResult(
                    True,
                    math.ceil(result.latency_ns),
                    actual_outputs,
                    output_artifacts,
                    freeze({
                        "provider": self.identity,
                        "xpu_metrics": result.to_dict()["metrics"],
                        "xpu_state_signature": result.state_signature,
                    }),
                    evidence_digest=result.evidence_digest,
                    retained_input_placements=retained_inputs,
                ))

        if results:
            best = {}
            for result in results:
                key = (
                    result.output_placements,
                    tuple(
                        (name, artifact.signature)
                        for name, artifact in result.retained_artifacts
                    ),
                )
                previous = best.get(key)
                if previous is None or result.latency_ns < previous.latency_ns:
                    best[key] = result
            return tuple(best.values())
        if internal_errors:
            return (PhysicalKernelCostResult(
                False,
                diagnostics=tuple(
                    "backend-error quarantined: " + message
                    for message, _error in internal_errors
                ),
            ),)
        return (PhysicalKernelCostResult(
            False,
            diagnostics=tuple(dict.fromkeys(rejected)) or (
                "XPU found no feasible placed-block execution",
            ),
        ),)

    def evaluate_inventory(
        self, kernel, tensors, current_inventory, current_artifacts,
    ):
        return self.evaluate_fixed_inputs(
            kernel, tensors, current_inventory, current_artifacts,
            {name: current_inventory[name] for name in kernel.inputs},
        )

    def evaluate_constrained_inputs(self, kernel, tensors, inventory, artifacts, selected, required):
        return self.evaluate_fixed_inputs(
            kernel, tensors, inventory, artifacts, selected, required_outputs=required
        )

    @property
    def statistics(self):
        return {
            "distributed_inputs_filtered": self._filtered_inputs,
            "capacity_lower_bound_pruned":
                self._capacity_lower_bound_pruned,
            "domain_pruned_placements": self._domain_pruned_placements,
            "backend_candidate_errors": self._backend_candidate_errors,
            "candidate_rejections": dict(sorted(
                self._candidate_rejections.items()
            )),
            "placed_block_sessions": len(self._sessions),
        }

    def state_signature(self, placements, artifacts):
        return (
            tuple(sorted(placements.items())),
            tuple(sorted(
                (name, artifact.signature)
                for name, artifact in artifacts.items()
            )),
        )

    def query_cache_key(self, kernel, inventory, artifacts, selected):
        """Complete in-process identity for a placed-block cost frontier."""

        return (
            dict(kernel.attributes)["segment_index"],
            tuple(sorted(inventory.items())),
            tuple(sorted(
                (name, artifact.signature)
                for name, artifact in artifacts.items()
            )),
            tuple(sorted(selected.items())),
        )

    def validate_live_state(self, tensors, placements, artifacts):
        return all(
            (entry.value_id or name.removeprefix("retained:")) in placements
            for name, entry in artifacts.items()
        )

    def update_artifacts(
        self,
        *,
        tensors,
        live_placements,
        previous_artifacts,
        result_artifacts,
        changed_placements,
    ):
        return {
            name: entry
            for name, entry in result_artifacts.items()
            if (entry.value_id or name.removeprefix("retained:"))
            in live_placements
        }

    def _install_xpu_source(self):
        source = str(self.config.source_root.resolve())
        loaded = sys.modules.get("xpu_roofline")
        if loaded is not None:
            loaded_path = Path(loaded.__file__).resolve()
            if not loaded_path.is_relative_to(Path(source)):
                raise ValueError(
                    f"xpu_roofline is already loaded from {loaded_path}, not {source}"
                )
        if source not in sys.path:
            sys.path.insert(0, source)

    def _record_rejection(self, message):
        if "automatic SUMMA binding" in message:
            category = "matrix_all_core_requires_summa"
        elif "online requested-input materialization to DRAM" in message:
            category = "new_dram_input_materialization"
        elif "output placement must match the chosen local decomposition" in message:
            category = "output_decomposition_mismatch"
        elif "output placement changes the selected logical regions" in message:
            category = "output_region_mismatch"
        elif "pointwise operands require matching requested regions" in message:
            category = "pointwise_input_region_mismatch"
        elif "capacity lower bound rejects candidate" in message:
            category = "optimizer_capacity_lower_bound"
        else:
            category = "other_typed_rejection"
        self._candidate_rejections[category] = (
            self._candidate_rejections.get(category, 0) + 1
        )

    def _session(self, segment_index):
        session = self._sessions.get(segment_index)
        if session is None:
            from xpu_roofline.application.placed_block import open_placed_block

            segment = self._segments[segment_index]
            session = open_placed_block(
                segment,
                {"$ref": {"provider": "examples", "id": self.config.hardware_id}},
                scheduler=self.config.scheduler,
            )
            self._sessions[segment_index] = session
        return session

    def _has_matrix(self, segment_index):
        from xpu_roofline.ir.semantic import SemanticKind

        return any(
            operation.kind is SemanticKind.CONTRACTION
            for operation in self._segments[segment_index].operations
        )

    def _capacity_lower_bound_diagnostic(
        self,
        segment_index,
        tensors,
        current_inventory,
        current_artifacts,
        selected_input_placements,
        selected_output_placements,
    ):
        capacity = getattr(self._domains, "capacity_by_domain", None)
        usage = getattr(self._domains, "usage_by_domain", None)
        placement_fact = getattr(self._domains, "placement_fact", None)
        if capacity is None or usage is None or placement_fact is None:
            return None

        required = (
            self._artifact_usage_by_domain(
                tensors, current_inventory, current_artifacts
            )
            if current_artifacts
            else usage(tensors, current_inventory)
        )
        capacities = capacity()

        # A changed requested placement must coexist with its source inventory
        # during delivery. Persistent output residents must also be admitted
        # before the old live state can be released.
        for name, placement in selected_input_placements.items():
            if placement == current_inventory[name]:
                continue
            fact = placement_fact(tensors[name], placement)
            if fact is None:
                continue
            required[fact.storage_domain] += fact.local_bytes
        has_matrix = self._has_matrix(segment_index)
        if not has_matrix:
            for name, placement in selected_output_placements.items():
                fact = placement_fact(tensors[name], placement)
                if fact is None or fact.storage_domain == "global-dram":
                    continue
                required[fact.storage_domain] += fact.local_bytes

        workspace = self._minimum_contraction_workspace(
            segment_index, selected_input_placements
        )
        if workspace:
            required.setdefault("core0-rsram", 0)
            required["core0-rsram"] += workspace

        violations = tuple(
            (domain, amount, capacities[domain])
            for domain, amount in sorted(required.items())
            if capacities.get(domain) is not None
            and amount > capacities[domain]
        )
        if not violations:
            return None
        details = ", ".join(
            f"{domain} requires at least {amount} bytes > {limit} bytes"
            for domain, amount, limit in violations
        )
        return f"capacity lower bound rejects candidate: {details}"

    def _minimum_contraction_workspace(
        self, segment_index, selected_input_placements
    ):
        from math import prod
        from xpu_roofline.ir.semantic import SemanticKind

        lower_bound = 0
        if any(
            thaw(placement.attributes)["owner"] == "all_cores"
            for placement in selected_input_placements.values()
        ):
            # XPU rejects this mapping before scheduling because public SUMMA
            # binding is unavailable. Do not attach a core0 workspace model to
            # an all-core candidate.
            return 0
        for operation in self._segments[segment_index].operations:
            if operation.kind is not SemanticKind.CONTRACTION:
                continue
            views = {view.tensor_id: view for view in operation.tensor_views}
            # Inputs already resident in core0 RSRAM can be consumed in place.
            # DRAM inputs require a local materialization in the public
            # contraction path and must coexist with the source inventory.
            input_bytes = sum(
                views[name].storage_bytes
                for name in operation.inputs
                if name in selected_input_placements
                and thaw(selected_input_placements[name].attributes)["memory"]
                == "dram"
            )
            output_bytes = sum(
                views[name].storage_bytes for name in operation.outputs
            )
            accumulator_bytes = sum(
                prod(extent for _axis, extent in views[name].valid_shape) * 4
                for name in operation.outputs
            )
            lower_bound = max(
                lower_bound,
                input_bytes + output_bytes + accumulator_bytes,
            )
        return lower_bound

    def _source_inventory(
        self,
        session,
        tensors,
        current_inventory,
        current_artifacts,
        requested_inputs,
    ):
        from xpu_roofline.application.placed_block_contracts import (
            SourceInventoryEntry,
        )

        entries = {}
        for name, entry in current_artifacts.items():
            if not isinstance(entry, SourceInventoryEntry):
                raise ValueError(f"foreign XPU inventory artifact for {name!r}")
            entries[name] = entry

        represented = {
            entry.value_id or name.removeprefix("retained:")
            for name, entry in entries.items()
        }
        for name, placement in current_inventory.items():
            if name not in represented:
                entries[name] = self._external_inventory_entry(
                    name, placement, tensors[name]
                )

        source = {}
        used = set()
        for port in session.input_views:
            candidates = tuple(
                (name, entry)
                for name, entry in entries.items()
                if (entry.value_id or name.removeprefix("retained:")) == port
            )
            if not candidates:
                raise ValueError(f"XPU inventory has no materialization for {port!r}")
            requested = requested_inputs[port]
            exact = tuple(
                item for item in candidates
                if item[1].placement == requested
            )
            primary = tuple(
                item for item in candidates
                if item[1].placement
                == self._encode(current_inventory[port]).xpu
            )
            name, entry = (exact or primary or candidates)[0]
            source[port] = entry
            used.add(name)

        for name, entry in entries.items():
            if name in used:
                continue
            key = name
            index = 1
            while key in source:
                key = f"inventory:{index}:{name}"
                index += 1
            source[key] = entry
        return source

    def _external_inventory_entry(self, name, placement, tensor):
        from xpu_roofline.application.placed_block_contracts import (
            SourceInventoryEntry,
        )

        encoded = self._encode(placement).xpu
        return SourceInventoryEntry(
            encoded,
            logical_shape=dict(tensor.shape),
            dtype=tensor.dtype,
            value_id=name,
            version=0,
            base_alignment_bytes=self.config.base_alignment_bytes,
        )

    def _decode_public_placement(self, tensor, public_placement):
        matches = tuple(
            placement
            for placement in self._domains.placements_for(tensor)
            # The optimizer's full TileLang domain deliberately retains
            # mesh_as_line.  It has no public XPU-contract encoding, so it
            # must be excluded from this reverse lookup rather than making a
            # returned, otherwise valid XPU placement fail to decode.
            for encoded in (self._try_encode(placement),)
            if encoded is not None and encoded.xpu == public_placement
        )
        if len(matches) != 1:
            raise ValueError(
                f"XPU returned an unknown/ambiguous placement for {tensor.id!r}"
            )
        return matches[0]

    def _artifact_usage_by_domain(
        self, tensors, current_inventory, artifacts
    ):
        capacity = self._domains.capacity_by_domain()
        usage = dict.fromkeys(capacity, 0)
        seen = set()
        for name, entry in artifacts.items():
            value_id = entry.value_id or name.removeprefix("retained:")
            if value_id not in current_inventory:
                continue
            identity = (
                entry.custody.signature if entry.custody is not None
                else entry.signature
            )
            if identity in seen:
                continue
            seen.add(identity)
            placement = self._decode_public_placement(
                tensors[value_id], entry.placement
            )
            fact = self._domains.placement_fact(
                tensors[value_id], placement
            )
            usage[fact.storage_domain] += fact.local_bytes
        return usage

    @staticmethod
    def _candidate_errors():
        from xpu_roofline.application.placed_block_contracts import (
            InfeasiblePlacementTransition,
            UnsupportedPlacementContract,
        )

        return (UnsupportedPlacementContract, InfeasiblePlacementTransition)

    def _try_encode(self, placement):
        try:
            return self._encode(placement)
        except (KeyError, TypeError, ValueError):
            return None

    @staticmethod
    def _encode(placement, tensor=None):
        from xpu_roofline.application.placed_block_contracts import PhysicalPlacement

        if placement.backend != "physical" or placement.kind != "tensor":
            raise ValueError("placement is not in the physical domain")
        value = thaw(placement.attributes)
        if value.get("mesh_placement") == "mesh_as_line":
            # The XPU public contract has only independent row/col bindings.
            # Encoding this as ``{"row": axis, "col": axis}`` would silently
            # turn TileLang's row-major linear partition into FullShard(axis,
            # axis), which has different per-core ownership for ragged shapes.
            raise ValueError(
                "XPU placed-block contract cannot encode TileLang "
                "mesh_as_line placement"
            )
        owner = value["owner"]
        if value["memory"] == "dram" and owner == "global":
            owner = "core0"
        encoded = PhysicalPlacement(
            memory=value["memory"],
            owner=owner,
            mesh_shape={"row": 4, "col": 4} if owner == "all_cores" else {},
            axis_bindings=value["axis_bindings"],
            replication_axes=tuple(value["replication_axes"]),
            local_format=value["local_format"],
            value_state=value["value_state"],
        )
        return _EncodedPlacement(placement, encoded)
