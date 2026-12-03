from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass

from ...model import KernelSpec, Placement, TensorSpec, TransitionCost, freeze
from .catalog import PLACEMENT_CATALOG_VERSION
from .placement import (
    dram_placement,
    placement_class,
    rsram_core0_placement,
    rsram_core_sharded_placement,
    rsram_entry_state,
)
from .recipes import RECIPE_CATALOG_VERSION, RecipePlan, recipe_plans
from .semantic import UnsupportedKernel, build_semantic_program


@dataclass(frozen=True)
class XpuBoundaryArtifact:
    """Backend-private producer proof carried outside placement identity."""

    tensor_id: str
    evidence_digest: str
    pipeline: object
    resident_bytes: tuple[tuple[str, int], ...] = ()

    @property
    def cache_key(self):
        return self.tensor_id, self.evidence_digest


@dataclass(frozen=True)
class _PreparedExecution:
    pipeline: object

    @property
    def latency_ns(self):
        return self.pipeline.schedule.makespan_ns


def _resident_bytes(pipeline, tensor_id: str) -> tuple[tuple[str, int], ...]:
    """Read actual terminal allocation extents without inferring from traffic."""
    endpoints = tuple(
        custody.source for custody in pipeline.terminal_custodies
        if custody.source.view.tensor_id == tensor_id
    )
    if not endpoints:
        endpoints = tuple(
            materialization.request.target
            for materialization in pipeline.terminal_materializations
            if materialization.request.target.view.tensor_id == tensor_id
        )
    totals = {}
    for endpoint in endpoints:
        memory = endpoint.placement.segments[-1].instance_id
        extent = (
            endpoint.materialization.allocation_bytes
            or endpoint.view.storage_bytes
        )
        totals[memory] = totals.get(memory, 0) + extent
    return tuple(sorted(totals.items()))


def _validate_actual_outputs(pipeline, output_classes) -> None:
    """Prove that scheduled terminal custody matches the claimed placement."""
    from xpu_roofline.contracts import ContractViolation
    from xpu_roofline.ir.tensor_view import prove_rectangular_partition

    for tensor_id, output_class in output_classes.items():
        materialized = tuple(
            item.request.target for item in pipeline.terminal_materializations
            if item.request.target.view.tensor_id == tensor_id
        )
        custodies = tuple(
            item.source for item in pipeline.terminal_custodies
            if item.source.view.tensor_id == tensor_id
        )
        endpoints = materialized or custodies
        if not endpoints:
            raise ContractViolation(
                f"{tensor_id}: requested output has no actual terminal custody"
            )
        prove_rectangular_partition(
            tuple(endpoint.view for endpoint in endpoints), tensor_id
        )
        memories = tuple(
            endpoint.placement.segments[-1].instance_id for endpoint in endpoints
        )
        if output_class == "dram":
            if any(not memory.endswith("/dram") for memory in memories):
                raise ContractViolation(
                    f"{tensor_id}: claimed DRAM output has non-DRAM custody"
                )
        elif output_class == "rsram_core0":
            if memories != ("cluster_r0c0/rsram",):
                raise ContractViolation(
                    f"{tensor_id}: claimed core0 output has different custody"
                )
        elif output_class == "rsram_core_sharded":
            if (len(memories) != 16 or len(set(memories)) != 16
                    or any(not memory.endswith("/rsram") for memory in memories)):
                raise ContractViolation(
                    f"{tensor_id}: claimed core shard lacks 16 unique RSRAM custodies"
                )
            shards = tuple(
                task.shard_placement for task in pipeline.physical.tasks
                if task.shard_placement is not None
                and any(binding.tensor_id == tensor_id and binding.access == "write"
                        for binding in task.memory_bindings)
            )
            first_axis = endpoints[0].view.logical_shape[0][0]
            if (len(shards) != 16
                    or {shard.member_id for shard in shards} != {
                        memory.rsplit("/", 1)[0] for memory in memories
                    }
                    or any(shard.group_axes != (("core", 16),)
                           or shard.axis_bindings != (("core", first_axis),)
                           for shard in shards)):
                raise ContractViolation(
                    f"{tensor_id}: physical shard plan disagrees with placement"
                )
        else:
            raise ContractViolation(
                f"{tensor_id}: unknown requested output class {output_class!r}"
            )


def evaluate_dram_transition(
    *,
    extensions,
    hardware_id: str,
    scheduler: str,
    kernel: KernelSpec,
    tensors: Mapping[str, TensorSpec],
    input_placements: Mapping[str, Placement],
    source_input_placements: Mapping[str, Placement] | None = None,
    input_artifacts: Mapping[str, object],
    requested_output_placements: Mapping[str, Placement],
    semantic=None,
    mapping_handle=None,
) -> TransitionCost:
    try:
        source_input_placements = source_input_placements or input_placements
        input_classes = {
            tensor_id: placement_class(input_placements[tensor_id], tensors[tensor_id])
            for tensor_id in kernel.inputs
        }
        source_classes = {
            tensor_id: placement_class(
                source_input_placements[tensor_id], tensors[tensor_id]
            )
            for tensor_id in kernel.inputs
        }
        if "rsram_mesh" in (*input_classes.values(), *source_classes.values()):
            raise ValueError(
                "exact row/col placement is encoded but current XPU mapping "
                "does not yet expose a matching recipe contract"
            )
        if set(requested_output_placements) != set(kernel.outputs):
            raise ValueError("requested outputs do not match kernel outputs")
        output_classes = {
            tensor_id: placement_class(
                requested_output_placements[tensor_id], tensors[tensor_id]
            )
            for tensor_id in kernel.outputs
        }
        if len(set(output_classes.values())) != 1:
            raise ValueError("validated XPU path requires one shared output placement class")
        semantic = semantic or build_semantic_program(kernel, tensors)
    except (KeyError, UnsupportedKernel, ValueError) as exc:
        return TransitionCost(False, diagnostics=(str(exc),))

    from xpu_roofline.application.imported_card_execution import (
        schedule_imported_semantic_card,
    )
    from xpu_roofline.contracts import ContractViolation, UnsupportedCapability

    entry_states = []
    for tensor_id, placement_kind in source_classes.items():
        view = semantic.root_view(tensor_id)
        if placement_kind == "rsram_core0":
            artifact = input_artifacts.get(tensor_id)
            if artifact is None:
                # An initial externally declared resident input has no producer
                # proof. Produced values must reuse their real custody below.
                entry_states.append(rsram_entry_state(view))
            elif isinstance(artifact, XpuBoundaryArtifact):
                from xpu_roofline.application.card_stage_handoff import (
                    terminal_card_handoff_source_states,
                )
                entry_states.extend(
                    state
                    for group in terminal_card_handoff_source_states(
                        artifact.pipeline,
                        ((artifact.tensor_id, view),),
                    )
                    for state in group
                )
            else:
                return TransitionCost(
                    False,
                    diagnostics=(
                        f"input {tensor_id!r} has foreign boundary custody",
                    ),
                )
    entry_states = tuple(entry_states)
    entry_source_memories = tuple(
        (tensor_id, "dram")
        for tensor_id, placement_kind in source_classes.items()
        if placement_kind == "dram"
    )
    output_class = next(iter(output_classes.values()))
    output_memory = "dram" if output_class == "dram" else "rsram"
    plans = recipe_plans(kernel.operation)
    family = "pointwise" if kernel.operation in {"gelu", "silu", "relu"} else "dense"
    uses_core0 = "rsram_core0" in input_classes.values() or output_class == "rsram_core0"
    uses_shards = (
        "rsram_core_sharded" in input_classes.values()
        or output_class == "rsram_core_sharded"
    )
    if uses_core0 and uses_shards:
        return TransitionCost(
            False,
            diagnostics=("core0-complete and core-sharded placements need an explicit reshard",),
        )
    if uses_core0:
        plans = (RecipePlan(f"{family}-core0", "core0"),)
    elif uses_shards:
        plans = (
            RecipePlan(f"{family}-batch-shard", "all_cores_batch"),
            RecipePlan(f"{family}-query-shard", "all_cores_query"),
        )
    if mapping_handle:
        plan_id = mapping_handle.get("plan_id")
        mapping_mode = mapping_handle.get("mapping_mode")
        plans = tuple(
            plan for plan in plans
            if plan.id == plan_id and plan.mapping_mode == mapping_mode
        )
        if not plans:
            return TransitionCost(
                False,
                diagnostics=("mapping contract disagrees with placement boundary",),
            )
    attempts = []
    rejected = []
    for plan in plans:
        try:
            if "rsram_core_sharded" in source_classes.values():
                sharded = tuple(
                    tensor_id for tensor_id, placement_kind in source_classes.items()
                    if placement_kind == "rsram_core_sharded"
                )
                artifacts = {}
                for tensor_id in sharded:
                    artifact = input_artifacts.get(tensor_id)
                    if not isinstance(artifact, XpuBoundaryArtifact):
                        raise ValueError(
                            f"distributed input {tensor_id!r} requires producer artifact"
                        )
                    artifacts[tensor_id] = artifact
                from xpu_roofline.application.card_pipeline import (
                    prepare_card_mapping,
                    schedule_prepared_card,
                )
                from xpu_roofline.application.card_stage_handoff import (
                    distributed_card_handoff_states,
                    terminal_card_handoff_source_states,
                )
                from xpu_roofline.application.imported_card_execution import (
                    bind_card_mapping,
                    resolve_card_hardware,
                )
                from xpu_roofline.compiler.mapping.generic_implementations import (
                    bind_generic_card_implementations,
                )

                reference = {
                    "$ref": {"provider": "examples", "id": hardware_id}
                }
                session = extensions.resolution_session()
                context = bind_card_mapping(
                    session, resolve_card_hardware(session, reference)
                )
                selected_semantic = bind_generic_card_implementations(
                    semantic, context.mapping.policy, mapping_mode=plan.mapping_mode
                )
                initial = tuple(
                    state
                    for tensor_id, artifact in artifacts.items()
                    for group in terminal_card_handoff_source_states(
                        artifact.pipeline,
                        ((artifact.tensor_id, semantic.root_view(tensor_id)),),
                    )
                    for state in group
                )
                source_memories = {
                    identity: (
                    "rsram" if placement_kind == "rsram_core_sharded" else "dram"
                    )
                    for identity, placement_kind in source_classes.items()
                }
                destinations = tuple(
                    (identity, output_memory) for identity in kernel.outputs
                )
                prepared = prepare_card_mapping(
                    selected_semantic,
                    context.hardware,
                    context.mapping.policy,
                    run_intracard_lowering=True,
                    source_memories=source_memories,
                    source_states=initial,
                    output_destinations=destinations,
                    tensor_timing_catalog=(
                        context.hardware_resolution.tensor_timing_catalog
                    ),
                    catalog=context.mapping.catalog,
                    bound_catalog=context.mapping.bound_catalog,
                )
                states = tuple(
                    state
                    for tensor_id, artifact in artifacts.items()
                    for state in distributed_card_handoff_states(
                        artifact.pipeline,
                        artifact.tensor_id,
                        prepared.physical,
                        tensor_id,
                        prepared.semantic,
                        context.hardware,
                    )
                )
                pipeline = schedule_prepared_card(
                    prepared,
                    context.hardware,
                    context.mapping.policy,
                    catalog=context.mapping.catalog,
                    bound_catalog=context.mapping.bound_catalog,
                    scheduler=scheduler,
                    entry_states=states,
                    output_destinations=destinations,
                )
                execution = _PreparedExecution(pipeline)
            else:
                execution = schedule_imported_semantic_card(
                    semantic,
                    hardware_reference={
                        "$ref": {"provider": "examples", "id": hardware_id}
                    },
                    extensions=extensions,
                    mapping_mode=plan.mapping_mode,
                    scheduler=scheduler,
                    entry_source_memories=entry_source_memories,
                    entry_states=entry_states or None,
                    output_memory=output_memory,
                )
            _validate_actual_outputs(execution.pipeline, output_classes)
        except (ContractViolation, UnsupportedCapability, ValueError) as exc:
            rejected.append(f"{plan.id}: {type(exc).__name__}: {exc}")
            continue
        attempts.append((execution.latency_ns, plan, execution))
    if not attempts:
        return TransitionCost(False, diagnostics=tuple(rejected))

    _latency, selected_plan, execution = min(
        attempts, key=lambda item: (item[0], item[1].id)
    )

    selected = tuple(
        (operation.id, operation.implementation_key)
        for operation in execution.pipeline.semantic.operations
    )
    output_rank = len(tensors[kernel.outputs[0]].shape)
    output_placement = {
        "dram": dram_placement(output_rank),
        "rsram_core0": rsram_core0_placement(output_rank),
        "rsram_core_sharded": rsram_core_sharded_placement(output_rank),
    }[output_class]
    outputs = tuple((tensor_id, output_placement) for tensor_id in kernel.outputs)
    payload = {
        "hardware_id": hardware_id,
        "inputs": {
            tensor_id: placement.to_dict()
            for tensor_id, placement in sorted(input_placements.items())
        },
        "source_inputs": {
            tensor_id: placement.to_dict()
            for tensor_id, placement in sorted(source_input_placements.items())
        },
        "kernel": kernel.id,
        "semantic_digest": semantic.canonical_digest,
        "latency_ns": math.ceil(execution.latency_ns),
        "outputs": {
            tensor_id: placement.to_dict() for tensor_id, placement in outputs
        },
        "recipes": selected,
        "recipe_plan": selected_plan.id,
        "placement_catalog": PLACEMENT_CATALOG_VERSION,
        "recipe_catalog": RECIPE_CATALOG_VERSION,
        "mapping_handle": mapping_handle or {},
        "scheduler": scheduler,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    artifacts = tuple(
        (tensor_id, XpuBoundaryArtifact(
            tensor_id,
            digest,
            execution.pipeline,
            _resident_bytes(execution.pipeline, tensor_id),
        ))
        for tensor_id in kernel.outputs
    )
    return TransitionCost(
        True,
        math.ceil(execution.latency_ns),
        outputs,
        freeze({
            "hardware_id": hardware_id,
            "placement_catalog": PLACEMENT_CATALOG_VERSION,
            "optimality": (
                "boundary-catalog-exact/recipe-catalog-exact/"
                "schedule-approximate"
            ),
            "recipe_plans_rejected": len(rejected),
            "recipe_plans_scheduled": len(attempts),
            "recipe_catalog": RECIPE_CATALOG_VERSION,
            "selected_recipe_plan": selected_plan.id,
            "selected_recipes": selected,
            "mapping_projection": mapping_handle or {},
            "scheduler": scheduler,
        }),
        evidence_digest=digest,
        output_artifacts=artifacts,
    )
