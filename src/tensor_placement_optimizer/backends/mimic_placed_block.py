from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import product
from typing import Mapping

from ..model import KernelSpec, PhysicalKernelCostResult, Placement, TensorSpec, TransitionCostEstimate, freeze


class PlacedBlockApiError(Exception):
    """Base class for typed placed-block API failures."""


class UnsupportedPlacementContract(PlacedBlockApiError):
    pass


class InfeasiblePlacementTransition(PlacedBlockApiError):
    pass


class InvalidPlacementRequest(PlacedBlockApiError):
    pass


class InternalXpuError(PlacedBlockApiError):
    pass


@dataclass(frozen=True)
class MimicCustodyHandle:
    cache_key: str


@dataclass(frozen=True)
class SourceInventoryEntry:
    placement: Placement
    custody: MimicCustodyHandle | None = None


@dataclass(frozen=True)
class RetainedValue:
    placement: Placement
    custody: MimicCustodyHandle | None = None


@dataclass(frozen=True)
class ProducedValue:
    placement: Placement
    custody: MimicCustodyHandle


@dataclass(frozen=True)
class PlacedBlockDiagnostic:
    kind: str
    message: str


@dataclass(frozen=True)
class PlacedBlockCostResult:
    feasible: bool
    latency_ns: int = 0
    retained_inputs: Mapping[str, RetainedValue] | None = None
    outputs: Mapping[str, ProducedValue] | None = None
    evidence_digest: str = ""
    metrics: Mapping[str, object] | None = None
    diagnostics: tuple[PlacedBlockDiagnostic, ...] = ()


@dataclass(frozen=True)
class SemanticPlacedBlock:
    kernel: KernelSpec
    tensors: Mapping[str, TensorSpec]


@dataclass(frozen=True)
class MimicHardwareReference:
    placements_by_tensor: Mapping[str, tuple[Placement, ...]]
    seed: int = 0
    min_latency_ns: int = 1
    max_latency_ns: int = 1000
    infeasible_percent: int = 0
    transition_scale_ns: int = 0


@dataclass(frozen=True)
class MimicQueryRecord:
    source_inventory: Mapping[str, SourceInventoryEntry]
    requested_inputs: Mapping[str, Placement]
    requested_outputs: Mapping[str, Placement] | None
    results: tuple[PlacedBlockCostResult, ...]


def open_placed_block(
    exported_program_or_semantic_block: SemanticPlacedBlock,
    hardware_reference: MimicHardwareReference,
    scheduler: str = "greedy",
) -> "MimicPlacedBlockSession":
    """Open one block once, matching the proposed XPU application API."""
    if not isinstance(exported_program_or_semantic_block, SemanticPlacedBlock):
        raise InvalidPlacementRequest("mimic provider requires SemanticPlacedBlock")
    if not isinstance(hardware_reference, MimicHardwareReference):
        raise InvalidPlacementRequest("mimic provider requires MimicHardwareReference")
    if scheduler != "greedy":
        raise UnsupportedPlacementContract(f"unsupported scheduler {scheduler!r}")
    return MimicPlacedBlockSession(
        exported_program_or_semantic_block, hardware_reference, scheduler
    )


class MimicPlacedBlockSession:
    def __init__(self, block, hardware, scheduler):
        _validate_hardware(hardware)
        self.block = block
        self.hardware_reference = hardware
        self.scheduler = scheduler
        self.records: list[MimicQueryRecord] = []

    def estimate_transition(self, *, source_inventory, requested_inputs):
        _validate_request(self.block.kernel, self.hardware_reference,
                          source_inventory, requested_inputs, None)
        return TransitionCostEstimate(
            "supported", self._transition_cost(source_inventory, requested_inputs),
            "synthetic mandatory conversion; identity costs zero",
        )

    def _transition_cost(self, source, requested):
        scale = self.hardware_reference.transition_scale_ns
        if scale == 0:
            return 0
        costs = []
        for name, placement in requested.items():
            if source[name].placement == placement:
                continue
            key = _stable_bytes((self.hardware_reference.seed, name,
                                 source[name].placement, placement))
            costs.append(1 + _number(key, b"transition") % scale)
        # Synthetic model allows simultaneous input conversions. The same
        # mandatory component is included in every complete candidate cost.
        return max(costs, default=0)

    def evaluate(
        self,
        source_inventory: Mapping[str, SourceInventoryEntry],
        requested_inputs: Mapping[str, Placement],
        requested_outputs: Mapping[str, Placement] | None = None,
        *, output_filter: Mapping[str, Placement] | None = None,
    ) -> tuple[PlacedBlockCostResult, ...]:
        kernel = self.block.kernel
        _validate_request(kernel, self.hardware_reference, source_inventory,
                          requested_inputs, requested_outputs)
        if output_filter:
            if requested_outputs is not None:
                raise InvalidPlacementRequest("output filter requires a frontier request")
            for name, placement in output_filter.items():
                domain = self.hardware_reference.placements_by_tensor.get(name, ())
                if name not in kernel.outputs or placement not in domain:
                    raise InvalidPlacementRequest("invalid output frontier filter")
        # Filtering restricts enumeration without changing a candidate's seeded
        # cost, retained custody, or evidence relative to the original frontier.
        request_key = _stable_bytes((
            ("schema", "mimic-placed-block-v1"),
            ("seed", self.hardware_reference.seed),
            ("scheduler", self.scheduler),
            ("kernel", kernel.id),
            ("operation", kernel.operation),
            ("source", tuple(sorted(
                (name, entry.placement,
                 entry.custody.cache_key if entry.custody else None)
                for name, entry in source_inventory.items()
            ))),
            ("requested_inputs", tuple(sorted(requested_inputs.items()))),
            ("requested_outputs", None if requested_outputs is None else
             tuple(sorted(requested_outputs.items()))),
        ))
        if self.hardware_reference.transition_scale_ns:
            request_key += _stable_bytes(("transition_scale_ns", self.hardware_reference.transition_scale_ns))
        evidence = hashlib.sha256(request_key).hexdigest()
        feasible = (_number(request_key, b"feasible") % 100 >=
                    self.hardware_reference.infeasible_percent)
        if not feasible:
            results = (PlacedBlockCostResult(
                feasible=False,
                evidence_digest=evidence,
                diagnostics=(PlacedBlockDiagnostic(
                    "InfeasiblePlacementTransition",
                    "mimic deterministic infeasible transition",
                ),),
            ),)
        else:
            if output_filter:
                frontier = product(*(
                    (output_filter[name],) if name in output_filter
                    else self.hardware_reference.placements_by_tensor[name]
                    for name in kernel.outputs
                ))
            else:
                frontier = _output_frontier(
                    kernel, self.hardware_reference, requested_outputs
                )
            transition_cost = self._transition_cost(source_inventory, requested_inputs)
            mapping_key = _stable_bytes((
                ("schema", "mimic-placed-block-v1"),
                ("seed", self.hardware_reference.seed),
                ("scheduler", self.scheduler),
                ("kernel", kernel.id),
                ("operation", kernel.operation),
                ("requested_inputs", tuple(sorted(requested_inputs.items()))),
            ))
            results = tuple(self._make_result(
                source_inventory, requested_inputs, outputs, mapping_key,
                evidence, transition_cost,
            ) for outputs in frontier)
        self.records.append(MimicQueryRecord(
            dict(source_inventory), dict(requested_inputs),
            None if requested_outputs is None else dict(requested_outputs), results,
        ))
        return results

    def _make_result(self, source, requested, output_placements, mapping_key, evidence, transition_cost):
        hardware = self.hardware_reference
        kernel = self.block.kernel
        result_key = mapping_key + _stable_bytes(output_placements)
        width = hardware.max_latency_ns - hardware.min_latency_ns + 1
        latency = hardware.min_latency_ns + _number(result_key, b"latency") % width
        latency += transition_cost
        retained = {}
        for name, requested_placement in requested.items():
            custody = source[name].custody if requested_placement == source[name].placement else None
            retained[name] = RetainedValue(requested_placement, custody)
        outputs = {
            name: ProducedValue(placement, MimicCustodyHandle(str(
                _number(result_key, b"custody-class:" + name.encode()) % 2
            )))
            for name, placement in zip(kernel.outputs, output_placements, strict=True)
        }
        return PlacedBlockCostResult(
            True, latency, retained, outputs,
            f"{evidence}:{hashlib.sha256(result_key).hexdigest()}",
            {"provider": "mimic", "seed": hardware.seed,
             "scheduler": self.scheduler},
        )


class MimicPlacedBlockCostModel:
    """Thin adapter from the strict placed-block API to the existing DP protocol."""

    def __init__(self, placements_by_tensor, *, seed=0, min_latency_ns=1,
                 max_latency_ns=1000, infeasible_percent=0, transition_scale_ns=0):
        self.hardware_reference = MimicHardwareReference(
            placements_by_tensor, seed, min_latency_ns, max_latency_ns,
            infeasible_percent, transition_scale_ns,
        )
        _validate_hardware(self.hardware_reference)
        self._sessions: dict[str, MimicPlacedBlockSession] = {}

    @property
    def seed(self):
        return self.hardware_reference.seed

    @property
    def identity(self):
        identity = f"mimic-placed-block-v1:seed={self.seed}"
        if self.hardware_reference.transition_scale_ns:
            identity += f":transition_scale_ns={self.hardware_reference.transition_scale_ns}"
        return identity

    def estimate_transition(self, kernel, tensors, inventory, artifacts, selected):
        session = self._sessions.get(kernel.id)
        if session is None:
            session = open_placed_block(
                SemanticPlacedBlock(kernel, tensors), self.hardware_reference
            )
            self._sessions[kernel.id] = session
        return session.estimate_transition(
            source_inventory={name: SourceInventoryEntry(inventory[name], artifacts.get(name))
                              for name in kernel.inputs},
            requested_inputs=selected,
        )

    @property
    def records(self):
        return [record for session in self._sessions.values()
                for record in session.records]

    def evaluate_fixed_inputs(self, kernel, tensors, current_inventory,
                              current_artifacts, selected_input_placements,
                              *, required_outputs=None):
        session = self._sessions.get(kernel.id)
        if session is None:
            session = open_placed_block(
                SemanticPlacedBlock(kernel, tensors), self.hardware_reference
            )
            self._sessions[kernel.id] = session
        source = {
            name: SourceInventoryEntry(
                current_inventory[name], current_artifacts.get(name)
            ) for name in kernel.inputs
        }
        return tuple(_to_dp_result(result) for result in session.evaluate(
            source_inventory=source,
            requested_inputs=selected_input_placements,
            requested_outputs=None,
            output_filter=required_outputs,
        ))

    def evaluate_constrained_inputs(self, kernel, tensors, inventory, artifacts, selected, required):
        return self.evaluate_fixed_inputs(
            kernel, tensors, inventory, artifacts, selected, required_outputs=required
        )

    def query_cache_key(self, kernel, inventory, artifacts, selected):
        return (
            tuple((name, inventory[name], artifacts.get(name)) for name in kernel.inputs),
            tuple(sorted(selected.items())),
        )

    def state_signature(self, placements, artifacts):
        return (tuple(sorted(placements.items())), tuple(sorted(
            (name, getattr(handle, "cache_key", repr(handle)))
            for name, handle in artifacts.items()
        )))

    def records_as_dicts(self):
        return tuple(
            _record_as_dict(record, kernel_id)
            for kernel_id, session in self._sessions.items()
            for record in session.records
        )


def _to_dp_result(result):
    retained = result.retained_inputs or {}
    outputs = result.outputs or {}
    return PhysicalKernelCostResult(
        result.feasible,
        result.latency_ns,
        tuple((name, value.placement) for name, value in outputs.items()),
        tuple((name, value.custody) for name, value in outputs.items()),
        freeze(result.metrics or {}),
        tuple(f"{item.kind}: {item.message}" for item in result.diagnostics),
        result.evidence_digest,
        tuple((name, value.placement) for name, value in retained.items()),
    )


def _validate_hardware(hardware):
    if type(hardware.transition_scale_ns) is not int or hardware.transition_scale_ns < 0:
        raise InvalidPlacementRequest("transition_scale_ns must be a nonnegative integer")
    if type(hardware.seed) is not int:
        raise InvalidPlacementRequest("seed must be an integer")
    if not 0 <= hardware.infeasible_percent <= 100:
        raise InvalidPlacementRequest("infeasible_percent must be between 0 and 100")
    if hardware.min_latency_ns < 0 or hardware.max_latency_ns < hardware.min_latency_ns:
        raise InvalidPlacementRequest("invalid latency range")


def _validate_request(kernel, hardware, source, inputs, outputs):
    if set(source) != set(kernel.inputs) or set(inputs) != set(kernel.inputs):
        raise InvalidPlacementRequest(
            "source_inventory and requested_inputs must exactly match block inputs"
        )
    for name, entry in source.items():
        if not isinstance(entry, SourceInventoryEntry):
            raise InvalidPlacementRequest(f"source_inventory[{name!r}] has invalid type")
        if entry.placement not in hardware.placements_by_tensor.get(name, ()):
            raise UnsupportedPlacementContract(f"unsupported source placement for {name!r}")
        if inputs[name] not in hardware.placements_by_tensor.get(name, ()):
            raise UnsupportedPlacementContract(f"unsupported requested input for {name!r}")
    if outputs is not None:
        if set(outputs) != set(kernel.outputs):
            raise InvalidPlacementRequest(
                "requested_outputs must exactly match block outputs"
            )
        for name, placement in outputs.items():
            if placement not in hardware.placements_by_tensor.get(name, ()):
                raise UnsupportedPlacementContract(
                    f"unsupported requested output for {name!r}"
                )


def _output_frontier(kernel, hardware, requested_outputs):
    if requested_outputs is not None:
        return (tuple(requested_outputs[name] for name in kernel.outputs),)
    domains = tuple(
        hardware.placements_by_tensor.get(name, ()) for name in kernel.outputs
    )
    if any(not domain for domain in domains):
        raise UnsupportedPlacementContract("missing output placement domain")
    return tuple(product(*domains))


def _record_as_dict(record, kernel_id):
    return {
        "kernel_id": kernel_id,
        "source_inventory": {name: {
            "placement": entry.placement.to_dict(),
            "custody": entry.custody.cache_key if entry.custody else None,
        } for name, entry in record.source_inventory.items()},
        "requested_inputs": _placements_dict(record.requested_inputs),
        "requested_outputs": None if record.requested_outputs is None else
        _placements_dict(record.requested_outputs),
        "results": [{
            "feasible": result.feasible,
            "latency_ns": result.latency_ns,
            "retained_inputs": {name: {
                "placement": value.placement.to_dict(),
                "custody": value.custody.cache_key if value.custody else None,
            } for name, value in (result.retained_inputs or {}).items()},
            "outputs": {name: {
                "placement": value.placement.to_dict(),
                "custody": value.custody.cache_key,
            } for name, value in (result.outputs or {}).items()},
            "evidence_digest": result.evidence_digest,
            "metrics": result.metrics or {},
            "diagnostics": [
                {"kind": item.kind, "message": item.message}
                for item in result.diagnostics
            ],
        } for result in record.results],
    }


def _stable_bytes(value):
    def encode(item):
        if isinstance(item, Placement):
            return item.to_dict()
        if isinstance(item, tuple):
            return [encode(child) for child in item]
        return item
    return json.dumps(encode(value), sort_keys=True, separators=(",", ":")).encode()


def _number(key, purpose):
    return int.from_bytes(hashlib.sha256(key + b"|" + purpose).digest()[:8])


def _placements_dict(rows):
    return {name: placement.to_dict() for name, placement in rows.items()}
