from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from ...model import KernelSpec, OptimizationProblem, TensorSpec, freeze
from ...request import XpuOptimizationRequest
from .config import XpuBackendConfig


@dataclass(frozen=True)
class CutCandidate:
    value_id: str
    producer_id: str
    consumer_ids: tuple[str, ...]
    accepted: bool
    recommended: bool = False
    reason: str = ""


@dataclass(frozen=True)
class XpuOptimizationSession:
    """PT2 intake and stage partitioning for physical placement optimization."""

    request: XpuOptimizationRequest
    source_root: Path
    exported_program: object
    source: object
    profile_metadata: dict
    input_shapes: tuple[tuple[str, tuple[int, ...]], ...]
    cut_candidates: tuple[CutCandidate, ...]

    @classmethod
    def from_request(cls, request: XpuOptimizationRequest, *, source_root: Path):
        XpuBackendConfig(source_root, _hardware_id(request)).validate()
        root = str(source_root.resolve())
        if root not in sys.path:
            sys.path.insert(0, root)

        from xpu_roofline.integrations.torch_export_semantic import (
            import_exported_semantic_program,
        )
        from xpu_roofline.integrations.torch_export_source import (
            load_exported_program_bytes,
        )

        extra = {"xroof.card.json": ""}
        exported = load_exported_program_bytes(
            request.workload.path.read_bytes(), extra_files=extra
        )
        metadata = json.loads(extra["xroof.card.json"] or "{}")
        shapes = request.workload.input_shapes or _default_input_shapes(metadata)
        if not shapes:
            raise ValueError(
                "PT2 has no default input shapes; provide advanced.input_shapes"
            )
        source = import_exported_semantic_program(
            exported,
            model_id=request.workload.model_id,
            input_shapes=dict(shapes),
        )
        return cls(
            request, source_root.resolve(), exported, source, metadata, shapes,
            discover_cut_candidates(source.program),
        )

    @property
    def recommended_cuts(self) -> tuple[str, ...]:
        if self.request.overrides.force_cuts:
            return self.request.overrides.force_cuts
        forbidden = set(self.request.overrides.forbid_cuts)
        return tuple(
            candidate.value_id
            for candidate in self.cut_candidates
            if candidate.accepted
            and candidate.recommended
            and candidate.value_id not in forbidden
        )

    def summary(self) -> dict:
        return {
            "model_id": self.request.workload.model_id,
            "input_shapes": dict(self.input_shapes),
            "operation_count": len(self.source.program.operations),
            "parameter_count": len(self.source.source_facts.parameters),
            "result_values": self.source.program.result_values,
            "recommended_cuts": self.recommended_cuts,
            "cut_candidates": [candidate.__dict__ for candidate in self.cut_candidates],
        }

    def partition(self, cuts: tuple[str, ...] | None = None):
        from xpu_roofline.application.card_stage_chain import ImportedCardStage
        from xpu_roofline.application.card_stage_partition import (
            operation_groups_at_values,
            partition_imported_card_stage,
        )

        selected = self.recommended_cuts if cuts is None else cuts
        accepted = {
            candidate.value_id for candidate in self.cut_candidates
            if candidate.accepted
        }
        if not set(selected) <= accepted:
            raise ValueError("partition cuts must be accepted typed values")
        program = self.source.program
        source = ImportedCardStage(program, program.external_tensor_ids)
        groups = (
            operation_groups_at_values(program, tuple((value,) for value in selected))
            if selected else (tuple(operation.id for operation in program.operations),)
        )
        return partition_imported_card_stage(
            source, handoff_memory="dram", operation_groups=groups
        )

    def kernel_partition(self, *, isolated_operations: frozenset[str] | None = None):
        from xpu_roofline.application.card_stage_partition import (
            partition_torch_operation_stages,
        )

        return partition_torch_operation_stages(
            self.source, isolated_operations=isolated_operations
        )

    def build_physical_segment_problem(self, cuts: tuple[str, ...] | None = None):
        return self._build_physical_partition(self.partition(cuts), "segment")

    def build_physical_kernel_cut_problem(
        self, *, isolated_operations: frozenset[str] | None = None,
    ):
        return self._build_physical_partition(
            self.kernel_partition(isolated_operations=isolated_operations), "kernel"
        )

    def _build_physical_partition(self, partition, prefix):
        from ...physical_domain import (
            EnumeratedPhysicalPlacementDomainProvider,
            row_col_reference_domain,
        )
        from .placed_block import XpuPlacedBlockProvider

        tensors, kernels, graph_inputs, graph_outputs = _graph_from_partition(
            partition, prefix
        )
        domains = EnumeratedPhysicalPlacementDomainProvider(row_col_reference_domain())
        tensors_by_id = {tensor.id: tensor for tensor in tensors}

        def global_dram(tensor_id):
            return next(
                placement
                for placement in domains.placements_for(tensors_by_id[tensor_id])
                if placement.to_dict()["attributes"]["storage_domain"] == "global-dram"
            )

        problem = OptimizationProblem(
            tensors,
            kernels,
            graph_inputs,
            graph_outputs,
            tuple((tensor_id, global_dram(tensor_id)) for tensor_id in graph_inputs),
            tuple((tensor_id, global_dram(tensor_id)) for tensor_id in graph_outputs)
            if self.request.output_policy == "gather" else (),
        )
        cost_model = XpuPlacedBlockProvider(
            XpuBackendConfig(self.source_root, _hardware_id(self.request)),
            tuple(stage.program for stage in partition.stages),
            domains,
        )
        return problem, domains, cost_model


def _graph_from_partition(partition, prefix):
    views = {}
    produced = set()
    for stage in partition.stages:
        for view in stage.program.root_values:
            views.setdefault(view.tensor_id, view)
        for identity in stage.program.result_values:
            views.setdefault(identity, stage.program.value_view(identity))
            produced.add(identity)
    tensors = tuple(
        TensorSpec(
            identity,
            view.logical_shape,
            view.dtype,
            "parameter" if view.role == "parameter" else
            "output" if identity in partition.stages[-1].program.result_values
            else "intermediate",
        )
        for identity, view in sorted(views.items())
    )
    graph_inputs = tuple(sorted(set(views) - produced))
    graph_outputs = partition.stages[-1].program.result_values
    kernels = tuple(
        KernelSpec(
            f"{prefix}_{index}",
            "xpu_segment",
            tuple(
                view.tensor_id
                for view in stage.program.root_values
                if view.tensor_id in {
                    tensor_id
                    for operation in stage.program.operations
                    for tensor_id in operation.inputs
                }
            ),
            tuple(
                tensor_id
                for tensor_id in stage.program.result_values
                if tensor_id in stage.program.produced_tensor_ids
            ),
            freeze({"segment_index": index}),
        )
        for index, stage in enumerate(partition.stages)
    )
    return tensors, kernels, graph_inputs, graph_outputs


def discover_cut_candidates(program) -> tuple[CutCandidate, ...]:
    from xpu_roofline.ir.semantic import SemanticKind
    from xpu_roofline.ir.tensor_view import ValueCompleteness

    producers = {}
    consumers = defaultdict(list)
    operations = {operation.id: operation for operation in program.operations}
    for operation in program.operations:
        for value in operation.outputs:
            if value in producers:
                raise ValueError(f"value {value!r} has multiple producers")
            producers[value] = operation.id
        for value in operation.inputs:
            consumers[value].append(operation.id)

    result_values = set(program.result_values)
    candidates = []
    for value_id, producer_id in producers.items():
        if value_id in result_values:
            continue
        consumer_ids = tuple(consumers.get(value_id, ()))
        producer = operations[producer_id]
        try:
            view = program.value_view(value_id)
            complete = (
                view.completeness is ValueCompleteness.COMPLETE
                and view.logical_shape == view.valid_shape == view.storage_shape
                and not any(offset for _axis, offset in view.offsets)
            )
        except Exception as exc:
            candidates.append(CutCandidate(
                value_id, producer_id, consumer_ids, False,
                reason=f"typed value unavailable: {exc}",
            ))
            continue
        if not consumer_ids:
            candidates.append(CutCandidate(
                value_id, producer_id, (), False, reason="value has no consumer",
            ))
            continue
        if not complete:
            candidates.append(CutCandidate(
                value_id, producer_id, consumer_ids, False,
                reason="value is not a complete compact boundary",
            ))
            continue
        if producer.state_transitions or any(
            operations[consumer].state_transitions for consumer in consumer_ids
        ):
            candidates.append(CutCandidate(
                value_id, producer_id, consumer_ids, False,
                reason="state transition crosses boundary",
            ))
            continue
        candidates.append(CutCandidate(
            value_id,
            producer_id,
            consumer_ids,
            True,
            producer.kind is SemanticKind.MAP
            and len(consumer_ids) == 1
            and operations[consumer_ids[0]].kind is SemanticKind.CONTRACTION,
        ))
    return tuple(candidates)


def _default_input_shapes(metadata: dict) -> tuple[tuple[str, tuple[int, ...]], ...]:
    profiles = metadata.get("profiles", ())
    default_id = metadata.get("default_profile_id")
    selected = next(
        (profile for profile in profiles if profile.get("id") == default_id),
        profiles[0] if profiles else None,
    )
    if selected is None:
        return ()
    return tuple(sorted(
        (str(name), tuple(int(extent) for extent in shape))
        for name, shape in selected.get("default_input_shapes", {}).items()
    ))


def _hardware_id(request: XpuOptimizationRequest) -> str:
    hardware_id = dict(request.hardware_reference).get("id")
    if not isinstance(hardware_id, str) or not hardware_id:
        raise ValueError("XPU hardware reference requires an id")
    return hardware_id
