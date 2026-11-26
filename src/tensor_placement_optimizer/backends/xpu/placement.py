from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ...model import FrozenValue, Placement, TensorSpec, freeze, thaw


@dataclass(frozen=True)
class MemoryPlacement:
    """Where each local shard is physically resident."""

    tier: str
    owner: str

    def validate(self) -> None:
        if self.tier not in {"dram", "asram", "wsram", "rsram"}:
            raise ValueError(f"unsupported XPU memory tier {self.tier!r}")
        if not self.owner:
            raise ValueError("XPU memory placement requires an owner")


@dataclass(frozen=True)
class ShardingSpec:
    """Two-level rank/core partitioning plus unresolved reduction state."""

    rank_placement: tuple[str | None, ...]
    core_placement: tuple[str | None, ...]
    partial_state: str | None = None

    def validate(self, tensor_rank: int) -> None:
        if (len(self.rank_placement) != tensor_rank
                or len(self.core_placement) != tensor_rank):
            raise ValueError("XPU sharding placement rank disagrees with tensor rank")
        if any(axis not in {None, "rank"} for axis in self.rank_placement):
            raise ValueError("rank placement axes must be null or 'rank'")
        if any(axis not in {None, "core", "x", "y"} for axis in self.core_placement):
            raise ValueError("core placement axes must be null or a declared core mesh axis")
        if self.rank_placement.count("rank") > 1:
            raise ValueError("one rank mesh axis cannot shard multiple tensor axes")
        for mesh_axis in ("core", "x", "y"):
            if self.core_placement.count(mesh_axis) > 1:
                raise ValueError(
                    f"core mesh axis {mesh_axis!r} cannot shard multiple tensor axes"
                )
        if self.partial_state not in {
            None, "sum:rank", "sum:core", "sum:x", "sum:y",
        }:
            raise ValueError(f"unsupported XPU partial state {self.partial_state!r}")


@dataclass(frozen=True)
class LocalFormat:
    """How one rank/core-local shard is arranged in its memory."""

    kind: str
    parameters: tuple[tuple[str, FrozenValue], ...] = ()

    def validate(self) -> None:
        if self.kind not in {
            "row_major", "column_major", "zz", "attention_tile", "packed_weight",
        }:
            raise ValueError(f"unsupported XPU local format {self.kind!r}")
        if len(dict(self.parameters)) != len(self.parameters):
            raise ValueError("XPU local format parameters must be unique")


@dataclass(frozen=True)
class XpuPlacementSpec:
    memory: MemoryPlacement
    sharding: ShardingSpec
    local_format: LocalFormat

    def validate(self, tensor_rank: int) -> None:
        self.memory.validate()
        self.sharding.validate(tensor_rank)
        self.local_format.validate()

    def to_placement(self) -> Placement:
        return Placement(
            "xpu",
            "tensor",
            freeze({
                "memory": {"tier": self.memory.tier, "owner": self.memory.owner},
                "sharding": {
                    "rank_placement": self.sharding.rank_placement,
                    "core_placement": self.sharding.core_placement,
                    "partial_state": self.sharding.partial_state,
                },
                "local_format": {
                    "kind": self.local_format.kind,
                    "parameters": dict(self.local_format.parameters),
                },
            }),
        )


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"XPU placement {label} must be a mapping")
    return value


def parse_placement(placement: Placement, tensor: TensorSpec) -> XpuPlacementSpec:
    if placement.backend != "xpu" or placement.kind != "tensor":
        raise ValueError(f"tensor {tensor.id!r} does not have an XPU tensor placement")
    value = _mapping(thaw(placement.attributes), "attributes")
    if set(value) != {"memory", "sharding", "local_format"}:
        raise ValueError("XPU placement requires memory, sharding, and local_format")
    memory = _mapping(value["memory"], "memory")
    sharding = _mapping(value["sharding"], "sharding")
    local_format = _mapping(value["local_format"], "local_format")
    if set(memory) != {"tier", "owner"}:
        raise ValueError("XPU memory placement requires tier and owner")
    if set(sharding) != {"rank_placement", "core_placement", "partial_state"}:
        raise ValueError(
            "XPU sharding requires rank_placement, core_placement, and partial_state"
        )
    if set(local_format) != {"kind", "parameters"}:
        raise ValueError("XPU local format requires kind and parameters")
    parameters = _mapping(local_format["parameters"], "local_format.parameters")
    spec = XpuPlacementSpec(
        MemoryPlacement(str(memory["tier"]), str(memory["owner"])),
        ShardingSpec(
            tuple(sharding["rank_placement"]),
            tuple(sharding["core_placement"]),
            sharding["partial_state"],
        ),
        LocalFormat(
            str(local_format["kind"]),
            tuple(sorted((str(key), freeze(item)) for key, item in parameters.items())),
        ),
    )
    spec.validate(len(tensor.shape))
    return spec


def _replicated_sharding(tensor_rank: int) -> ShardingSpec:
    return ShardingSpec((None,) * tensor_rank, (None,) * tensor_rank, None)


def dram_placement(tensor_rank: int = 2) -> Placement:
    return XpuPlacementSpec(
        MemoryPlacement("dram", "global"),
        _replicated_sharding(tensor_rank),
        LocalFormat("row_major"),
    ).to_placement()


def rsram_core0_placement(tensor_rank: int = 2) -> Placement:
    return XpuPlacementSpec(
        MemoryPlacement("rsram", "cluster_r0c0"),
        _replicated_sharding(tensor_rank),
        LocalFormat("row_major"),
    ).to_placement()


def rsram_core_sharded_placement(
    tensor_rank: int = 2, *, tensor_axis: int = 0
) -> Placement:
    axes: list[str | None] = [None] * tensor_rank
    axes[tensor_axis] = "core"
    return XpuPlacementSpec(
        MemoryPlacement("rsram", "all_cores"),
        ShardingSpec((None,) * tensor_rank, tuple(axes), None),
        LocalFormat("row_major"),
    ).to_placement()


def rsram_mesh_placement(
    tensor_rank: int,
    axis_bindings: Mapping[str, int],
) -> Placement:
    """Encode an optimizer row/col placement without changing its shard meaning.

    XPU names the four-by-four card axes ``y`` (row) and ``x`` (column).
    Binding both axes to one tensor axis is equivalently represented by the
    row-major flattened 16-member ``core`` axis.
    """
    if set(axis_bindings) - {"row", "col"}:
        raise ValueError("XPU mesh placement only accepts row/col bindings")
    if any(type(axis) is not int or not 0 <= axis < tensor_rank
           for axis in axis_bindings.values()):
        raise ValueError("XPU mesh binding names an invalid tensor axis")
    core_axes: list[str | None] = [None] * tensor_rank
    row = axis_bindings.get("row")
    col = axis_bindings.get("col")
    if row is not None and row == col:
        core_axes[row] = "core"
    else:
        if row is not None:
            core_axes[row] = "y"
        if col is not None:
            core_axes[col] = "x"
    return XpuPlacementSpec(
        MemoryPlacement("rsram", "all_cores"),
        ShardingSpec((None,) * tensor_rank, tuple(core_axes), None),
        LocalFormat("row_major"),
    ).to_placement()


def placement_class(placement: Placement, tensor: TensorSpec) -> str:
    spec = parse_placement(placement, tensor)
    rank = len(tensor.shape)
    if spec == parse_placement(dram_placement(rank), tensor):
        return "dram"
    if spec == parse_placement(rsram_core0_placement(rank), tensor):
        return "rsram_core0"
    if spec == parse_placement(rsram_core_sharded_placement(rank), tensor):
        return "rsram_core_sharded"
    if (spec.memory == MemoryPlacement("rsram", "all_cores")
            and spec.sharding.partial_state is None
            and spec.local_format == LocalFormat("row_major")):
        return "rsram_mesh"
    raise ValueError(
        f"tensor {tensor.id!r} has an unsupported XPU placement {spec!r}"
    )


def placement_memory(placement: Placement, tensor: TensorSpec) -> str:
    return "dram" if placement_class(placement, tensor) == "dram" else "rsram"


def rsram_entry_state(view):
    """Create typed external inventory for the validated A4E core0 boundary."""
    from xpu_roofline.contracts import EvidenceStatus
    from xpu_roofline.domain.deployment.placement import (
        PlacementDomain,
        PlacementPath,
        PlacementSegment,
    )
    from xpu_roofline.ir.boundary import (
        BoundaryLifecycle,
        BoundaryMaterialization,
        BoundaryTensorState,
    )

    path = PlacementPath((
        PlacementSegment(PlacementDomain.SYSTEM, "local"),
        PlacementSegment(PlacementDomain.CARD, "card0"),
        PlacementSegment(PlacementDomain.CORE, "cluster_r0c0"),
        PlacementSegment(PlacementDomain.MEMORY, "cluster_r0c0/rsram"),
    ))
    state = BoundaryTensorState(
        view,
        path,
        BoundaryMaterialization(
            resident=True,
            inventory_ref=f"tensor-placement-optimizer:{view.materialization_identity}",
        ),
        BoundaryLifecycle(),
        EvidenceStatus.ESTIMATE_ONLY,
    )
    state.validate()
    return state


def rsram_core_sharded_entry_states(view):
    """Expand one logical core-sharded placement into 16 typed A4E states."""
    from dataclasses import replace

    from xpu_roofline.contracts import EvidenceStatus
    from xpu_roofline.domain.deployment.placement import (
        PlacementDomain,
        PlacementPath,
        PlacementSegment,
    )
    from xpu_roofline.ir.boundary import (
        BoundaryLifecycle,
        BoundaryMaterialization,
        BoundaryTensorState,
    )
    from xpu_roofline.ir.physical import PhysicalAxisSlice, PhysicalShardPlacement

    axis, extent = view.logical_shape[0]
    if extent % 16:
        raise ValueError("validated A4E core sharding requires axis 0 divisible by 16")
    shard_extent = extent // 16
    members = tuple(
        f"cluster_r{row}c{column}" for row in range(4) for column in range(4)
    )
    expected = tuple((member, (("core", index),)) for index, member in enumerate(members))
    states = []
    for index, member in enumerate(members):
        offset = index * shard_extent
        valid = ((axis, shard_extent), *view.valid_shape[1:])
        offsets = ((axis, offset), *view.offsets[1:])
        local_view = replace(view, valid_shape=valid, storage_shape=valid, offsets=offsets)
        path = PlacementPath((
            PlacementSegment(PlacementDomain.SYSTEM, "local"),
            PlacementSegment(PlacementDomain.CARD, "card0"),
            PlacementSegment(PlacementDomain.CORE, member),
            PlacementSegment(PlacementDomain.MEMORY, f"{member}/rsram"),
        ))
        shard = PhysicalShardPlacement(
            f"tensor-placement-optimizer:{view.tensor_id}:core-shard",
            "all_cores",
            member,
            (("core", 16),),
            expected,
            (("core", index),),
            (("core", axis),),
            (PhysicalAxisSlice(axis, offset, shard_extent, extent),),
        )
        state = BoundaryTensorState(
            local_view,
            path,
            BoundaryMaterialization(
                resident=True,
                inventory_ref=(
                    f"tensor-placement-optimizer:{view.materialization_identity}:{member}"
                ),
            ),
            BoundaryLifecycle(),
            EvidenceStatus.ESTIMATE_ONLY,
            shard,
        )
        state.validate()
        states.append(state)
    return tuple(states)
