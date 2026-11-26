from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Mapping

from .model import KernelSpec, Placement, PlacementTransition, TensorSpec, freeze, thaw


@dataclass(frozen=True)
class DomainAxis:
    name: str
    kind: str = "parallel"

    def validate(self) -> None:
        if not self.name or self.kind not in {"parallel", "reduction"}:
            raise ValueError("domain axis requires a name and parallel/reduction kind")


@dataclass(frozen=True)
class TensorAccess:
    tensor_id: str
    axes: tuple[tuple[str, str], ...]

    def tensor_axis_for(self, domain_axis: str) -> str | None:
        return dict(self.axes).get(domain_axis)


@dataclass(frozen=True)
class KernelDomain:
    axes: tuple[DomainAxis, ...]
    accesses: tuple[TensorAccess, ...]

    def validate(self, kernel: KernelSpec, tensors: Mapping[str, TensorSpec]) -> None:
        for axis in self.axes:
            axis.validate()
        axis_names = tuple(axis.name for axis in self.axes)
        if len(set(axis_names)) != len(axis_names):
            raise ValueError("kernel domain axes must be unique")
        access_by_tensor = {access.tensor_id: access for access in self.accesses}
        if len(access_by_tensor) != len(self.accesses):
            raise ValueError("kernel domain tensor accesses must be unique")
        if set(access_by_tensor) != set((*kernel.inputs, *kernel.outputs)):
            raise ValueError("kernel domain must describe every input and output")
        for access in self.accesses:
            tensor_axes = {name for name, _extent in tensors[access.tensor_id].shape}
            domains = tuple(domain for domain, _tensor in access.axes)
            projected = tuple(tensor for _domain, tensor in access.axes)
            if (len(set(domains)) != len(domains)
                    or any(domain not in axis_names for domain in domains)
                    or any(tensor not in tensor_axes for tensor in projected)):
                raise ValueError(f"invalid tensor access for {access.tensor_id!r}")


def domain_placement(
    tensor: TensorSpec,
    bindings: tuple[tuple[str, str], ...] = (),
    *,
    partial: tuple[tuple[str, str], ...] = (),
    memory: str = "device",
    linearization: str = "row_major",
) -> Placement:
    tensor_axes = {axis for axis, _extent in tensor.shape}
    if (len({physical for physical, _tensor in bindings}) != len(bindings)
            or any(axis not in tensor_axes for _physical, axis in bindings)
            or len({physical for physical, _operation in partial}) != len(partial)):
        raise ValueError("invalid domain placement")
    return Placement("domain", "tensor", freeze({
        "memory": memory,
        "axis_bindings": tuple(
            {"physical_axis": physical, "tensor_axis": axis}
            for physical, axis in bindings
        ),
        "partial": tuple(
            {"physical_axis": physical, "operation": operation}
            for physical, operation in partial
        ),
        "local_format": "row_major",
        "linearization": linearization,
    }))


def parse_domain_placement(placement: Placement) -> dict:
    if placement.backend != "domain" or placement.kind != "tensor":
        raise ValueError("expected a domain tensor placement")
    value = thaw(placement.attributes)
    return {
        **value,
        "axis_bindings": tuple(
            (item["physical_axis"], item["tensor_axis"])
            for item in value["axis_bindings"]
        ),
        "partial": tuple(
            (item["physical_axis"], item["operation"])
            for item in value["partial"]
        ),
    }


class DomainPlacementSearchSpace:
    """Derive joint tensor placements from kernel-domain bindings."""

    identity = "kernel-domain-bindings/1"

    def __init__(
        self,
        domains: Mapping[str, KernelDomain],
        *,
        physical_axes: tuple[str, ...] = ("row", "col"),
    ) -> None:
        if (not physical_axes or len(set(physical_axes)) != len(physical_axes)
                or any(not axis for axis in physical_axes)):
            raise ValueError("physical axes must be unique nonempty names")
        self.domains = dict(domains)
        self.physical_axes = physical_axes

    def transition_candidates(self, kernel, tensors, input_placements):
        domain = self.domains[kernel.id]
        domain.validate(kernel, tensors)
        axis_by_name = {axis.name: axis for axis in domain.axes}
        access_by_tensor = {
            access.tensor_id: access for access in domain.accesses
        }
        transitions = []
        # Each physical axis is either unused or bound to one kernel-domain
        # axis. Multiple physical axes may bind the same domain axis.
        for targets in product((None, *axis_by_name), repeat=len(self.physical_axes)):
            domain_bindings = tuple(
                (physical, target)
                for physical, target in zip(self.physical_axes, targets, strict=True)
                if target is not None
            )
            required = tuple(
                (tensor_id, self._project(
                    tensors[tensor_id], access_by_tensor[tensor_id],
                    domain_bindings, axis_by_name, is_output=False,
                ))
                for tensor_id in kernel.inputs
            )
            produced = tuple(
                (tensor_id, self._project(
                    tensors[tensor_id], access_by_tensor[tensor_id],
                    domain_bindings, axis_by_name, is_output=True,
                ))
                for tensor_id in kernel.outputs
            )
            transitions.append(PlacementTransition(
                required,
                produced,
                "domain-binding",
                freeze({
                    "bindings": tuple(
                        {"physical_axis": physical, "domain_axis": axis}
                        for physical, axis in domain_bindings
                    ),
                    "linearization": "row_major",
                }),
            ))
        return tuple(transitions)

    @staticmethod
    def _project(tensor, access, domain_bindings, axis_by_name, *, is_output):
        bindings = []
        partial = []
        for physical_axis, domain_axis in domain_bindings:
            tensor_axis = access.tensor_axis_for(domain_axis)
            if tensor_axis is not None:
                bindings.append((physical_axis, tensor_axis))
            elif is_output and axis_by_name[domain_axis].kind == "reduction":
                partial.append((physical_axis, "sum"))
        return domain_placement(
            tensor, tuple(bindings), partial=tuple(partial)
        )
