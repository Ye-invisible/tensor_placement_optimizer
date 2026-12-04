from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from ...request import XpuOptimizationRequest
from ...model import thaw
from ...model import KernelSpec, OptimizationProblem, TensorSpec, freeze
from .cost_model import XpuBackendConfig, XpuCostModel
from .evaluator import evaluate_dram_transition
from .placement import dram_placement


@dataclass(frozen=True)
class CutCandidate:
    value_id: str
    producer_id: str
    consumer_ids: tuple[str, ...]
    accepted: bool
    recommended: bool = False
    reason: str = ""


@dataclass(frozen=True)
class WholeProgramCandidate:
    plan_id: str
    feasible: bool
    latency_ns: int = 0
    selected_recipes: tuple[tuple[str, str], ...] = ()
    diagnostic: str = ""


@dataclass(frozen=True)
class XpuPlanSelection:
    selected_kind: str
    total_latency_ns: int
    selected_plan_id: str
    cuts: tuple[str, ...]
    whole_program_candidates: tuple[WholeProgramCandidate, ...]
    segmented_result: object | None = None
    kernel_cut_result: object | None = None


@dataclass(frozen=True)
class XpuOptimizationSession:
    """Private Torch/XPU intake facts retained outside the generic DP model."""

    request: XpuOptimizationRequest
    source_root: Path
    exported_program: object
    source: object
    profile_metadata: dict
    input_shapes: tuple[tuple[str, tuple[int, ...]], ...]
    cut_candidates: tuple[CutCandidate, ...]

    @classmethod
    def from_request(
        cls,
        request: XpuOptimizationRequest,
        *,
        source_root: Path,
    ) -> "XpuOptimizationSession":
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
        candidates = discover_cut_candidates(source.program)
        return cls(
            request, source_root.resolve(), exported, source, metadata, shapes,
            candidates,
        )

    @property
    def recommended_cuts(self) -> tuple[str, ...]:
        forced = self.request.overrides.force_cuts
        if forced:
            return forced
        forbidden = set(self.request.overrides.forbid_cuts)
        return tuple(
            candidate.value_id for candidate in self.cut_candidates
            if candidate.accepted and candidate.recommended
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
        """Partition through XPU's typed stage owner, never by graph slicing."""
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
            operation_groups_at_values(
                program, tuple((value,) for value in selected)
            )
            if selected
            else (tuple(operation.id for operation in program.operations),)
        )
        return partition_imported_card_stage(
            source, handoff_memory="dram", operation_groups=groups
        )

    def build_optimization_problem(self, cuts: tuple[str, ...] | None = None):
        return self._problem_from_partition(self.partition(cuts), "segment")

    def kernel_partition(self, *, isolated_operations: frozenset[str] | None = None):
        from xpu_roofline.application.card_stage_partition import (
            partition_torch_operation_stages,
        )

        return partition_torch_operation_stages(
            self.source, isolated_operations=isolated_operations
        )

    def build_kernel_cut_problem(self):
        return self._problem_from_partition(self.kernel_partition(), "kernel")

    def build_physical_kernel_cut_problem(
        self, *, isolated_operations: frozenset[str] | None = None
    ):
        """Build physical DP over per-operation or explicitly grouped stages."""
        partition = self.kernel_partition(isolated_operations=isolated_operations)
        return self._build_physical_partition(partition, "kernel")

    def build_physical_segment_problem(
        self, cuts: tuple[str, ...] | None = None,
    ):
        """Build physical DP over automatic or explicitly selected value cuts."""
        return self._build_physical_partition(
            self.partition(cuts), "segment"
        )

    def _build_physical_partition(self, partition, prefix):
        legacy_problem, _legacy_cost = self._problem_from_partition(
            partition, prefix
        )
        from ...physical_domain import (
            EnumeratedPhysicalPlacementDomainProvider,
            row_col_reference_domain,
        )
        from .placed_block import XpuPlacedBlockProvider

        domains = EnumeratedPhysicalPlacementDomainProvider(
            row_col_reference_domain()
        )

        def global_dram(tensor_id):
            from ...model import thaw

            return next(
                placement for placement in domains.placements_for(
                    legacy_problem.tensors_by_id[tensor_id]
                )
                if thaw(placement.attributes)["storage_domain"] == "global-dram"
            )

        problem = OptimizationProblem(
            legacy_problem.tensors,
            legacy_problem.kernels,
            legacy_problem.graph_inputs,
            legacy_problem.graph_outputs,
            tuple(
                (tensor_id, global_dram(tensor_id))
                for tensor_id in legacy_problem.graph_inputs
            ),
            tuple(
                (tensor_id, global_dram(tensor_id))
                for tensor_id in legacy_problem.graph_outputs
            ),
        )
        cost_model = XpuPlacedBlockProvider(
            XpuBackendConfig(
                self.source_root,
                _hardware_id(self.request),
            ),
            tuple(
                _placed_block_program(kernel, stage.program, legacy_problem.tensors_by_id)
                for kernel, stage in zip(
                    legacy_problem.kernels, partition.stages, strict=True
                )
            ),
            domains,
        )
        return problem, domains, cost_model

    def _problem_from_partition(self, partition, prefix):
        views = {}
        produced = set()
        for stage in partition.stages:
            for view in stage.program.root_values:
                views.setdefault(view.tensor_id, view)
            for identity in stage.program.result_values:
                view = stage.program.value_view(identity)
                views.setdefault(identity, view)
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
                f"segment_{index}",
                # Stable public handle; the semantic program remains private.
                "xpu_segment",
                tuple(
                    view.tensor_id
                    for view in stage.program.root_values
                    if view.tensor_id in {
                        identity
                        for operation in stage.program.operations
                        for identity in operation.inputs
                    }
                ),
                tuple(
                    identity
                    for identity in stage.program.result_values
                    if identity in stage.program.produced_tensor_ids
                ),
                freeze({"segment_index": index}),
            )
            for index, stage in enumerate(partition.stages)
        )
        kernels = tuple(
            KernelSpec(
                f"{prefix}_{index}", kernel.operation, kernel.inputs,
                kernel.outputs, kernel.attributes,
            )
            for index, kernel in enumerate(kernels)
        )
        by_id = {tensor.id: tensor for tensor in tensors}
        initial = tuple(
            (identity, dram_placement(len(by_id[identity].shape)))
            for identity in graph_inputs
        )
        required = tuple(
            (identity, dram_placement(len(by_id[identity].shape)))
            for identity in graph_outputs
        )
        return OptimizationProblem(
            tensors, kernels, graph_inputs, graph_outputs, initial, required,
        ), XpuSegmentCostModel(
            XpuBackendConfig(
                self.source_root,
                _hardware_id(self.request),
            ),
            tuple(stage.program for stage in partition.stages),
        )

    def evaluate_whole_program(self) -> tuple[WholeProgramCandidate, ...]:
        """Evaluate the same declared mapping catalog used by segmented DP."""
        from xpu_roofline.application import build_example_extensions
        from xpu_roofline.application.torch_execution_options import (
            parse_generic_card_recipes,
            resolve_torch_execution_options,
        )
        from xpu_roofline.application.torch_export_card import schedule_exported_card

        profiles = self.profile_metadata.get("profiles", ())
        profile = profiles[0] if profiles else {"options": {}}
        original_options = dict(profile.get("options", {}))
        hardware_reference = {"$ref": thaw(self.request.hardware_reference)}
        extensions = build_example_extensions(self.source_root / "examples")
        common = dict(
            model_id=self.request.workload.model_id,
            input_shapes=dict(self.input_shapes),
            hardware_reference=hardware_reference,
            extensions=extensions,
            include_trace=False,
        )
        candidates = []
        for plan_id, mode in (
            ("core0", "core0"),
            ("batch-shard", "all_cores_batch"),
            ("query-shard", "all_cores_query"),
        ):
            options = dict(original_options)
            raw_recipes = options.pop("generic_recipes", None)
            recipes = (
                parse_generic_card_recipes(raw_recipes)
                if plan_id == "core0" and raw_recipes is not None else None
            )
            options["mapping_mode"] = mode
            try:
                execution = schedule_exported_card(
                    self.exported_program,
                    generic_recipes=recipes,
                    _resolved_policy=resolve_torch_execution_options(options),
                    **common,
                )
                latency = _execution_latency(execution)
                semantic = _execution_semantic(execution)
                selected = tuple(
                    (operation.id, operation.implementation_key)
                    for operation in semantic.operations
                )
                candidates.append(WholeProgramCandidate(
                    plan_id, True, latency, selected,
                ))
            except Exception as exc:
                candidates.append(WholeProgramCandidate(
                    plan_id, False,
                    diagnostic=f"{type(exc).__name__}: {exc}",
                ))
        return tuple(candidates)

    def optimize(self) -> XpuPlanSelection:
        """Compare no-cut baseline and the current automatic segmentation."""
        from ...optimizer import optimize

        whole = self.evaluate_whole_program()
        feasible_whole = tuple(candidate for candidate in whole if candidate.feasible)
        segmented = None
        if self.recommended_cuts:
            problem, cost_model = self.build_optimization_problem()
            segmented = optimize(problem, cost_model)
        kernel_problem, kernel_cost_model = self.build_kernel_cut_problem()
        kernel_cut = optimize(kernel_problem, kernel_cost_model)
        alternatives = [
            (candidate.latency_ns, "whole_program", candidate.plan_id)
            for candidate in feasible_whole
        ]
        if segmented is not None:
            alternatives.append((
                segmented.total_latency_ns,
                "segmented",
                "+".join(self.recommended_cuts),
            ))
        alternatives.append((
            kernel_cut.total_latency_ns,
            "kernel_cut",
            "per-kernel",
        ))
        latency, kind, plan_id = min(alternatives)
        return XpuPlanSelection(
            kind,
            latency,
            plan_id,
            self.recommended_cuts if kind == "segmented" else (),
            whole,
            segmented,
            kernel_cut,
        )

    def mapping_coverage(self) -> tuple[dict, ...]:
        problem, cost_model = self.build_kernel_cut_problem()
        rows = []
        for kernel in problem.kernels:
            axis_inputs = {
                tensor_id: cost_model.search_space.placements_for(
                    problem.tensors_by_id[tensor_id]
                )
                for tensor_id in kernel.inputs
            }
            axis_outputs = {
                tensor_id: cost_model.search_space.placements_for(
                    problem.tensors_by_id[tensor_id]
                )
                for tensor_id in kernel.outputs
            }
            rows.append({
                "kernel_id": kernel.id,
                "search_space": cost_model.search_space.identity,
                "physical_axes": list(cost_model.search_space.physical_axes),
                "axis_domain_input_counts": {
                    name: len(placements) for name, placements in axis_inputs.items()
                },
                "axis_domain_output_counts": {
                    name: len(placements) for name, placements in axis_outputs.items()
                },
                "input_placement_counts": {
                    name: len(placements) for name, placements in axis_inputs.items()
                },
                "output_placement_counts": {
                    name: len(placements) for name, placements in axis_outputs.items()
                },
            })
        return tuple(rows)


class XpuSegmentCostModel(XpuCostModel):
    def __init__(self, config, segments):
        super().__init__(config)
        self._segments = segments

    @property
    def identity(self):
        return super().identity + "-segments"

    def evaluate(
        self, kernel, tensors, input_placements, input_artifacts,
        requested_output_placements,
    ):
        return self._evaluate_segment(
            kernel, tensors, input_placements, input_artifacts,
            requested_output_placements, mapping_handle=None,
        )

    def _evaluate_segment(
        self, kernel, tensors, input_placements, input_artifacts,
        requested_output_placements, *, mapping_handle,
    ):
        index = dict(kernel.attributes)["segment_index"]
        artifact_key = tuple(sorted(
            (identity, artifact.cache_key)
            for identity, artifact in input_artifacts.items()
            if hasattr(artifact, "cache_key")
        ))
        key = (
            kernel, tuple(sorted(input_placements.items())), artifact_key,
            tuple(sorted(requested_output_placements.items())),
            mapping_handle["plan_id"] if mapping_handle else "auto",
        )
        cached = self._cache.get(key)
        if cached is not None:
            self._cache_hits += 1
            return cached
        self._cache_misses += 1
        result = evaluate_dram_transition(
            extensions=self._extensions,
            hardware_id=self.config.hardware_id,
            scheduler=self.config.scheduler,
            kernel=kernel,
            tensors=tensors,
            input_placements=input_placements,
            input_artifacts=input_artifacts,
            requested_output_placements=requested_output_placements,
            semantic=self._segments[index],
            mapping_handle=mapping_handle,
        )
        self._cache[key] = result
        return result


def discover_cut_candidates(program) -> tuple[CutCandidate, ...]:
    """Find complete typed produced values; recommendation remains conservative."""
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
        recommended = (
            producer.kind is SemanticKind.MAP
            and len(consumer_ids) == 1
            and operations[consumer_ids[0]].kind is SemanticKind.CONTRACTION
        )
        candidates.append(CutCandidate(
            value_id, producer_id, consumer_ids, True, recommended,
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
    shapes = selected.get("default_input_shapes", {})
    return tuple(sorted(
        (str(name), tuple(int(extent) for extent in shape))
        for name, shape in shapes.items()
    ))


def _hardware_id(request: XpuOptimizationRequest) -> str:
    reference = dict(request.hardware_reference)
    hardware_id = reference.get("id")
    if not isinstance(hardware_id, str) or not hardware_id:
        raise ValueError("XPU hardware reference requires an id")
    return hardware_id


def _placed_block_program(kernel, program, tensors):
    """Normalize supported one-op stages to the public standalone block form."""
    if len(program.operations) != 1:
        return program
    operation = program.operations[0]
    from xpu_roofline.ir.semantic import SemanticKind

    if operation.kind is SemanticKind.CONTRACTION:
        operation_name = "matmul"
    elif (operation.kind is SemanticKind.MAP
          and operation.performance_key in {
              "elementwise.gelu", "elementwise.silu", "elementwise.relu"
          }):
        operation_name = operation.performance_key.rsplit(".", 1)[-1]
    else:
        return program
    from .semantic import UnsupportedKernel, build_semantic_program

    normalized = KernelSpec(
        kernel.id,
        operation_name,
        kernel.inputs,
        kernel.outputs,
        kernel.attributes,
    )
    try:
        return build_semantic_program(
            normalized, tensors, preserve_axis_names=True
        )
    except UnsupportedKernel:
        return program


def _execution_latency(execution) -> int:
    if hasattr(execution, "schedule"):
        return execution.schedule.makespan_ns
    if hasattr(execution, "execution"):
        return execution.execution.latency_ns
    if hasattr(execution, "chain"):
        return execution.chain.latency_ns
    raise ValueError("XPU whole-program result has no latency")


def _execution_semantic(execution):
    if hasattr(execution, "semantic"):
        return execution.semantic
    if hasattr(execution, "source"):
        return execution.source.program
    raise ValueError("XPU whole-program result has no semantic program")
