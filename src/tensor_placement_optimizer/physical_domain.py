from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import prod

from .model import Placement, TensorSpec, freeze, thaw


_DTYPE_BYTES = {
    "bool": 1, "int8": 1, "uint8": 1, "fp16": 2, "bf16": 2,
    "int32": 4, "fp32": 4,
}


@dataclass(frozen=True)
class _AxisBinding:
    physical_axis: str
    tensor_axis: int


@dataclass(frozen=True)
class _AxisPlacement:
    bindings: tuple[_AxisBinding, ...] = ()
    # ``mesh_as_line`` is intentionally distinct from binding both physical
    # axes to the same tensor dimension.  TileLang assigns the former by a
    # row-major linear core id, while the latter shards by row and then col.
    mesh_as_line_axis: int | None = None


def _enumerate_axis_placements(
    tensor_rank: int, physical_axes: tuple[str, ...],
) -> tuple[_AxisPlacement, ...]:
    row_col = tuple(
        _AxisPlacement(tuple(
            _AxisBinding(physical_axis, tensor_axis)
            for physical_axis, tensor_axis in zip(
                physical_axes, targets, strict=True
            )
            if tensor_axis is not None
        ))
        for targets in product((None, *range(tensor_rank)), repeat=len(physical_axes))
    )
    if physical_axes == ("row", "col"):
        return row_col + tuple(
            _AxisPlacement(mesh_as_line_axis=axis)
            for axis in range(tensor_rank)
        )
    return row_col


@dataclass(frozen=True)
class PhysicalAxisSpec:
    name: str
    degree: int

    def validate(self) -> None:
        if (not isinstance(self.name, str) or not self.name
                or type(self.degree) is not int or self.degree <= 0):
            raise ValueError("physical axis requires a name and positive degree")


@dataclass(frozen=True)
class StorageDomainSpec:
    id: str
    memory: str
    owner: str
    physical_axes: tuple[str, ...] = ()
    local_formats: tuple[str, ...] = ("row_major",)
    capacity_bytes: int | None = None

    def validate(self, axes: dict[str, PhysicalAxisSpec]) -> None:
        if (not self.id or not self.memory or not self.owner
                or len(set(self.physical_axes)) != len(self.physical_axes)
                or not set(self.physical_axes) <= set(axes)
                or not self.local_formats
                or len(set(self.local_formats)) != len(self.local_formats)
                or any(not value for value in self.local_formats)
                or self.capacity_bytes is not None and (
                    type(self.capacity_bytes) is not int
                    or self.capacity_bytes <= 0)):
            raise ValueError(f"invalid storage domain {self.id!r}")


@dataclass(frozen=True)
class HardwarePlacementDomain:
    id: str
    physical_axes: tuple[PhysicalAxisSpec, ...]
    storage_domains: tuple[StorageDomainSpec, ...]

    def validate(self) -> None:
        axes = {axis.name: axis for axis in self.physical_axes}
        if (not self.id or len(axes) != len(self.physical_axes)
                or not self.storage_domains
                or len({domain.id for domain in self.storage_domains})
                != len(self.storage_domains)):
            raise ValueError("invalid hardware placement domain")
        for axis in self.physical_axes:
            axis.validate()
        for domain in self.storage_domains:
            domain.validate(axes)


@dataclass(frozen=True)
class PhysicalPlacementFacts:
    placement: Placement
    storage_domain: str
    axis_placement: _AxisPlacement
    replication_axes: tuple[str, ...]
    local_shape: tuple[tuple[str, int], ...]
    local_bytes: int
    local_format: str


class EnumeratedPhysicalPlacementDomainProvider:
    def __init__(self, hardware: HardwarePlacementDomain) -> None:
        hardware.validate()
        self.hardware = hardware
        self._cache: dict[str, tuple[PhysicalPlacementFacts, ...]] = {}
        self._facts_by_placement: dict[str, dict[Placement, PhysicalPlacementFacts]] = {}

    def facts_for(self, tensor: TensorSpec) -> tuple[PhysicalPlacementFacts, ...]:
        cached = self._cache.get(tensor.id)
        if cached is None:
            cached = enumerate_tensor_placements(tensor, self.hardware)
            self._cache[tensor.id] = cached
            self._facts_by_placement[tensor.id] = {
                fact.placement: fact for fact in cached
            }
        return cached

    def placements_for(self, tensor: TensorSpec) -> tuple[Placement, ...]:
        return tuple(fact.placement for fact in self.facts_for(tensor))

    def validate_live_state(
        self,
        tensors: dict[str, TensorSpec],
        placements: dict[str, Placement],
    ) -> bool:
        """Check aggregate per-domain resident bytes after liveness pruning."""
        usage = {domain.id: 0 for domain in self.hardware.storage_domains}
        for tensor_id, placement in placements.items():
            self.facts_for(tensors[tensor_id])
            fact = self._facts_by_placement[tensor_id].get(placement)
            if fact is None:
                return False
            usage[fact.storage_domain] += fact.local_bytes
        return all(
            domain.capacity_bytes is None
            or usage[domain.id] <= domain.capacity_bytes
            for domain in self.hardware.storage_domains
        )

    def placement_fact(
        self, tensor: TensorSpec, placement: Placement
    ) -> PhysicalPlacementFacts | None:
        self.facts_for(tensor)
        return self._facts_by_placement[tensor.id].get(placement)

    def capacity_by_domain(self) -> dict[str, int | None]:
        return {
            domain.id: domain.capacity_bytes
            for domain in self.hardware.storage_domains
        }

    def usage_by_domain(
        self,
        tensors: dict[str, TensorSpec],
        placements: dict[str, Placement],
    ) -> dict[str, int]:
        usage = {domain.id: 0 for domain in self.hardware.storage_domains}
        for tensor_id, placement in placements.items():
            fact = self.placement_fact(tensors[tensor_id], placement)
            if fact is None:
                raise ValueError(
                    f"placement for {tensor_id!r} is outside its physical domain"
                )
            usage[fact.storage_domain] += fact.local_bytes
        return usage


class FilteredPhysicalPlacementDomainProvider:
    """Restrict a physical domain to declared storage domains."""

    def __init__(
        self,
        source: EnumeratedPhysicalPlacementDomainProvider,
        allowed_storage_domains: tuple[str, ...],
    ) -> None:
        self.source = source
        self.allowed = frozenset(allowed_storage_domains)

    def placements_for(self, tensor: TensorSpec) -> tuple[Placement, ...]:
        return tuple(
            placement
            for placement in self.source.placements_for(tensor)
            if thaw(placement.attributes)["storage_domain"] in self.allowed
        )

    def placement_fact(
        self, tensor: TensorSpec, placement: Placement,
    ) -> PhysicalPlacementFacts | None:
        if placement not in self.placements_for(tensor):
            return None
        return self.source.placement_fact(tensor, placement)

    def validate_live_state(
        self,
        tensors: dict[str, TensorSpec],
        placements: dict[str, Placement],
    ) -> bool:
        return all(
            placement in self.placements_for(tensors[tensor_id])
            for tensor_id, placement in placements.items()
        ) and self.source.validate_live_state(tensors, placements)

    def capacity_by_domain(self) -> dict[str, int | None]:
        return self.source.capacity_by_domain()

    def usage_by_domain(
        self,
        tensors: dict[str, TensorSpec],
        placements: dict[str, Placement],
    ) -> dict[str, int]:
        return self.source.usage_by_domain(tensors, placements)


def enumerate_tensor_placements(
    tensor: TensorSpec,
    hardware: HardwarePlacementDomain,
) -> tuple[PhysicalPlacementFacts, ...]:
    """Enumerate structurally valid persistent placements for one tensor."""
    hardware.validate()
    if tensor.dtype not in _DTYPE_BYTES:
        raise ValueError(f"unsupported placement dtype {tensor.dtype!r}")
    axis_specs = {axis.name: axis for axis in hardware.physical_axes}
    logical_axes = tuple(name for name, _extent in tensor.shape)
    logical_extents = tuple(extent for _name, extent in tensor.shape)
    results = []
    for storage in hardware.storage_domains:
        for axis_placement in _enumerate_axis_placements(
            len(tensor.shape), storage.physical_axes
        ):
            shard_factors = [1] * len(tensor.shape)
            if axis_placement.mesh_as_line_axis is not None:
                mesh_axis = axis_placement.mesh_as_line_axis
                shard_factors[mesh_axis] = prod(
                    axis_specs[axis].degree for axis in storage.physical_axes
                )
            else:
                for binding in axis_placement.bindings:
                    shard_factors[binding.tensor_axis] *= axis_specs[
                        binding.physical_axis
                    ].degree
            local_shape = tuple(
                # MeshTensor uses a uniform, ceiling-rounded local slot.  The
                # valid extent on trailing cores may be smaller.
                (name, (extent + factor - 1) // factor)
                for (name, extent), factor in zip(
                    tensor.shape, shard_factors, strict=True
                )
            )
            local_bytes = (
                prod(extent for _name, extent in local_shape)
                * _DTYPE_BYTES[tensor.dtype]
            )
            if (storage.capacity_bytes is not None
                    and local_bytes > storage.capacity_bytes):
                continue
            if axis_placement.mesh_as_line_axis is not None:
                replication_axes = ()
                binding_rows = ()
                mesh_placement = "mesh_as_line"
                mesh_as_line_axis = logical_axes[
                    axis_placement.mesh_as_line_axis
                ]
            else:
                bound_axes = {
                    binding.physical_axis for binding in axis_placement.bindings
                }
                replication_axes = tuple(
                    axis for axis in storage.physical_axes
                    if axis not in bound_axes
                )
                binding_rows = tuple(
                    (binding.physical_axis, logical_axes[binding.tensor_axis])
                    for binding in axis_placement.bindings
                )
                mesh_as_line_axis = None
                mesh_placement = (
                    "replicated" if not binding_rows
                    else "row_shard" if len(binding_rows) == 1
                    and binding_rows[0][0] == "row"
                    else "col_shard" if len(binding_rows) == 1
                    and binding_rows[0][0] == "col"
                    else "full_shard"
                )
            shard_rows = tuple(
                (logical_axes[index], factor)
                for index, factor in enumerate(shard_factors) if factor != 1
            )
            for local_format in storage.local_formats:
                placement = Placement(
                    "physical", "tensor", freeze({
                        "hardware_domain": hardware.id,
                        "storage_domain": storage.id,
                        "memory": storage.memory,
                        "owner": storage.owner,
                        "axis_bindings": binding_rows,
                        "replication_axes": replication_axes,
                        "mesh_placement": mesh_placement,
                        "mesh_as_line_axis": mesh_as_line_axis,
                        "shard_factors": shard_rows,
                        "local_shape": local_shape,
                        "local_format": local_format,
                        "value_state": "complete",
                    }),
                )
                results.append(PhysicalPlacementFacts(
                    placement, storage.id, axis_placement, replication_axes,
                    local_shape, local_bytes, local_format,
                ))
    unique = {}
    for result in results:
        unique.setdefault(result.placement, result)
    return tuple(unique.values())


def row_col_reference_domain() -> HardwarePlacementDomain:
    return HardwarePlacementDomain(
        "row-col-4x4-v1",
        (PhysicalAxisSpec("row", 4), PhysicalAxisSpec("col", 4)),
        (
            StorageDomainSpec(
                "global-dram", "dram", "global", (), ("row_major",),
                4_000_000_000,
            ),
            StorageDomainSpec(
                "core0-rsram", "rsram", "core0", (), ("row_major",),
                1_048_576,
            ),
            StorageDomainSpec(
                "all-core-rsram", "rsram", "all_cores", ("row", "col"),
                ("row_major",), 1_048_576,
            ),
        ),
    )
