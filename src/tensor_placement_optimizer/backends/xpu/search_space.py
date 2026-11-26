from __future__ import annotations

from itertools import product

from ...axis_space import enumerate_axis_placements
from ...model import PlacementTransition, freeze
from .placement import (
    dram_placement,
    rsram_core0_placement,
    rsram_core_sharded_placement,
)


class XpuAxisPlacementSearchSpace:
    """Axis-domain search projected into placements accepted by XPU."""

    identity = "xpu-axis-bindings/1"
    physical_axes = ("core",)

    def placements_for(self, tensor):
        rank = len(tensor.shape)
        placements = []
        for binding in enumerate_axis_placements(rank, self.physical_axes):
            if not binding.bindings:
                placements.extend((
                    dram_placement(rank),
                    rsram_core0_placement(rank),
                ))
                continue
            bound_axes = tuple(
                item.tensor_axis for item in binding.bindings
                if item.physical_axis == "core"
            )
            # The generic domain enumerator can express every tensor axis. The
            # pinned XPU adapter has only proved flattened-core sharding on
            # logical axis 0, so its codec fails closed for the other bindings.
            if bound_axes != (0,) or tensor.shape[0][1] % 16:
                continue
            placements.append(
                rsram_core_sharded_placement(rank, tensor_axis=0)
            )
        return tuple(dict.fromkeys(placements))

    def transition_candidates(self, kernel, tensors, input_placements):
        domains = []
        for tensor_id in kernel.inputs:
            tensor = tensors[tensor_id]
            current = input_placements[tensor_id]
            if tensor.role == "parameter":
                domains.append((current,))
                continue
            domains.append(tuple(dict.fromkeys((
                current, *self.placements_for(tensor),
            ))))
        output_domains = tuple(
            self.placements_for(tensors[tensor_id])
            for tensor_id in kernel.outputs
        )
        return tuple(
            PlacementTransition(
                tuple(zip(kernel.inputs, input_choices, strict=True)),
                tuple(zip(kernel.outputs, output_choices, strict=True)),
                "axis-binding-transition",
                freeze({
                    "physical_axes": self.physical_axes,
                    "linearization": "row_major",
                }),
            )
            for input_choices in product(*domains)
            for output_choices in product(*output_domains)
        )
