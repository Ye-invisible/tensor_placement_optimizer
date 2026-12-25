from __future__ import annotations

import json
from pathlib import Path
import sys
import importlib

from ...model import OptimizationProblem
from ...physical_domain import EnumeratedPhysicalPlacementDomainProvider, row_col_reference_domain
from ...request import XpuOptimizationRequest
from ..xpu.session import (
    CutCandidate,
    XpuOptimizationSession,
    _default_input_shapes,
    _graph_from_partition,
    _hardware_id,
    discover_cut_candidates,
)
from .config import ArchlabBackendConfig


def _install_archlab_aliases(source: Path) -> object:
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    import archlab
    loaded = sys.modules.get("xpu_roofline")
    if loaded is not None and loaded is not archlab:
        raise ValueError("xpu_roofline is already loaded; start a fresh process for ArchLab")
    sys.modules["xpu_roofline"] = archlab
    # The inherited provider uses these old import paths internally.  Alias
    # the already-loaded ArchLab modules so Python does not create a second
    # semantic class hierarchy under the legacy package name.
    for name in (
        "archlab._version",
        "archlab.application.placed_block",
        "archlab.application.placed_block_contracts",
        "archlab.ir.semantic",
        "archlab.ir.tensor_view",
    ):
        module = importlib.import_module(name)
        sys.modules["xpu_roofline" + name.removeprefix("archlab")] = module
    return archlab


class ArchlabPlacedBlockProvider(__import__(
    "tensor_placement_optimizer.backends.xpu.placed_block", fromlist=["XpuPlacedBlockProvider"]
).XpuPlacedBlockProvider):
    """Reuse the backend-neutral adapter logic with the ArchLab module root."""

    @staticmethod
    def reusable_input_rejection(results):
        # ArchLab placed_block_localization checks these predicates using
        # only the operation geometry and the two requested matrix layouts.
        # Never carry next_inventory, capacity failures or transport errors
        # between different live states.
        return (isinstance(results, tuple) and len(results) == 1
                and not results[0].feasible and results[0].diagnostics in (
                    ("matrix inputs require the same declared member mesh",),
                    ("K-sharded placement requires compatible M/K and K/N member regions",),
                    ("one mesh dimension cannot shard both matrix output axes",),
                ))

    def _install_xpu_source(self):
        _install_archlab_aliases(self.config.source_root.resolve())
        # The adapter's imports are intentionally all public placed-block
        # modules.  ArchLab 2.7.2 preserves those module layouts below its new
        # package root; this alias avoids duplicating provider logic.
    @property
    def identity(self) -> str:
        from archlab import __version__

        return f"archlab-{__version__}-placed-block/1"

    def _session(self, segment_index):
        session = self._sessions.get(segment_index)
        if session is None:
            from archlab.application.placed_block import open_placed_block

            session = open_placed_block(
                self._segments[segment_index],
                {"$ref": {"provider": "examples", "id": self.config.hardware_id}},
                scheduler=self.config.scheduler,
            )
            self._sessions[segment_index] = session
        return session

    def inheritance_kinds(self, kernels):
        """ArchLab encodes some reductions and materializations as MAP."""
        def classify(op):
            if op.kind.value == 'map' and (op.reduction_axes or op.reduction_operation):
                return "reduction"
            if op.id.endswith("/materialize") or op.index_select or op.topk_select:
                return "layout_change"
            return op.kind.value
        return {k.id: tuple(classify(op) for op in segment.operations)
                for k, segment in zip(kernels, self._segments, strict=True)}

    def _has_matrix(self, segment_index):
        from archlab.ir.semantic import SemanticKind

        return any(operation.kind is SemanticKind.CONTRACTION
                   for operation in self._segments[segment_index].operations)


class ArchlabOptimizationSession(XpuOptimizationSession):
    """PT2 intake and kernel partitioning backed by ArchLab 2.7.2."""

    @classmethod
    def from_request(cls, request: XpuOptimizationRequest, *, source_root: Path):
        config = ArchlabBackendConfig(source_root, _hardware_id(request))
        config.validate()
        _install_archlab_aliases(source_root.resolve())

        from archlab.integrations.torch_export_semantic import import_exported_semantic_program
        from archlab.integrations.torch_export_source import load_exported_program_bytes

        extra = {"xroof.card.json": ""}
        exported = load_exported_program_bytes(request.workload.path.read_bytes(), extra_files=extra)
        metadata = json.loads(extra["xroof.card.json"] or "{}")
        shapes = request.workload.input_shapes or _default_input_shapes(metadata)
        if not shapes:
            raise ValueError("PT2 has no default input shapes; provide advanced.input_shapes")
        source = import_exported_semantic_program(
            exported, model_id=request.workload.model_id, input_shapes=dict(shapes)
        )
        return cls(request, source_root.resolve(), exported, source, metadata, shapes,
                   discover_cut_candidates(source.program))

    def partition(self, cuts: tuple[str, ...] | None = None):
        from archlab.application.card_stage_chain import ImportedCardStage
        from archlab.application.card_stage_partition import (
            operation_groups_at_values,
            partition_imported_card_stage,
        )

        selected = self.recommended_cuts if cuts is None else cuts
        accepted = {candidate.value_id for candidate in self.cut_candidates if candidate.accepted}
        if not set(selected) <= accepted:
            raise ValueError("partition cuts must be accepted typed values")
        program = self.source.program
        source = ImportedCardStage(program, program.external_tensor_ids)
        groups = (operation_groups_at_values(program, tuple((value,) for value in selected))
                  if selected else (tuple(operation.id for operation in program.operations),))
        return partition_imported_card_stage(source, handoff_memory="dram", operation_groups=groups)

    def build_group_problem(self, groups):
        from archlab.application.card_stage_chain import ImportedCardStage
        from archlab.application.card_stage_partition import partition_imported_card_stage

        program = self.source.program
        partition = partition_imported_card_stage(
            ImportedCardStage(program, program.external_tensor_ids),
            handoff_memory="dram", operation_groups=groups,
        )
        return self._build_physical_partition(partition, "kernel")

    def kernel_partition(self, *, isolated_operations: frozenset[str] | None = None):
        from archlab.application.card_stage_partition import partition_torch_operation_stages

        return partition_torch_operation_stages(self.source, isolated_operations=isolated_operations)

    def _build_physical_partition(self, partition, prefix):
        tensors, kernels, graph_inputs, graph_outputs = _graph_from_partition(partition, prefix)
        domains = EnumeratedPhysicalPlacementDomainProvider(row_col_reference_domain())
        tensors_by_id = {tensor.id: tensor for tensor in tensors}

        def global_dram(tensor_id):
            return next(item for item in domains.placements_for(tensors_by_id[tensor_id])
                        if item.to_dict()["attributes"]["storage_domain"] == "global-dram")

        problem = OptimizationProblem(
            tensors, kernels, graph_inputs, graph_outputs,
            tuple((name, global_dram(name)) for name in graph_inputs),
            tuple((name, global_dram(name)) for name in graph_outputs)
            if self.request.output_policy == "gather" else (),
        )
        provider = ArchlabPlacedBlockProvider(
            ArchlabBackendConfig(self.source_root, _hardware_id(self.request)),
            tuple(stage.program for stage in partition.stages), domains,
        )
        return problem, domains, provider


__all__ = ["ArchlabOptimizationSession", "ArchlabPlacedBlockProvider", "CutCandidate"]
