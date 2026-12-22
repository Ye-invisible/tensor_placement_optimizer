import unittest
from math import prod

from tensor_placement_optimizer.model import TensorSpec, thaw
from tensor_placement_optimizer.physical_domain import (
    EnumeratedPhysicalPlacementDomainProvider, HardwarePlacementDomain,
    PhysicalAxisSpec, StorageDomainSpec,
    enumerate_tensor_placements, row_col_reference_domain,
)


class PhysicalPlacementDomainTests(unittest.TestCase):
    def test_live_state_capacity_counts_residents_jointly(self):
        hardware = HardwarePlacementDomain(
            "tiny", (),
            (StorageDomainSpec(
                "tiny-rsram", "rsram", "core0", (),
                ("row_major",), 16,
            ),),
        )
        tensors = {
            name: TensorSpec(name, (("M", 6),), "bf16")
            for name in ("a", "b")
        }
        domains = EnumeratedPhysicalPlacementDomainProvider(hardware)
        placements = {
            name: domains.placements_for(tensor)[0]
            for name, tensor in tensors.items()
        }

        self.assertTrue(domains.validate_live_state(
            tensors, {"a": placements["a"]}
        ))
        self.assertFalse(domains.validate_live_state(tensors, placements))

    def test_four_tensor_domains_are_enumerated_independently(self):
        tensors = (
            TensorSpec("x", (("M", 32), ("K", 64)), "bf16"),
            TensorSpec("w", (("K", 64), ("N", 128)), "bf16", "parameter"),
            TensorSpec("h", (("M", 32), ("N", 128)), "bf16"),
            TensorSpec("y", (("M", 32), ("N", 128)), "bf16", "output"),
        )
        hardware = row_col_reference_domain()

        domains = {
            tensor.id: enumerate_tensor_placements(tensor, hardware)
            for tensor in tensors
        }

        self.assertEqual(
            {tensor_id: len(domain) for tensor_id, domain in domains.items()},
            {"x": 13, "w": 13, "h": 13, "y": 13},
        )
        self.assertEqual(prod(len(domain) for domain in domains.values()), 28_561)

    def test_rank_two_tensor_includes_tilelang_mesh_as_line_placements(self):
        tensor = TensorSpec("c", (("M", 32), ("N", 64)), "bf16")
        placements = enumerate_tensor_placements(
            tensor, row_col_reference_domain()
        )
        by_storage = {}
        for placement in placements:
            by_storage.setdefault(placement.storage_domain, []).append(placement)
        self.assertEqual({key: len(value) for key, value in by_storage.items()}, {
            "global-dram": 1, "core0-rsram": 1, "all-core-rsram": 11,
        })
        self.assertEqual(len(placements), 13)
        line_axes = {
            thaw(placement.placement.attributes)["mesh_as_line_axis"]
            for placement in by_storage["all-core-rsram"]
            if thaw(placement.placement.attributes)["mesh_placement"]
            == "mesh_as_line"
        }
        self.assertEqual(line_axes, {"M", "N"})

    def test_same_tensor_axis_may_bind_row_and_col(self):
        tensor = TensorSpec("c", (("M", 32), ("N", 64)), "bf16")
        placements = enumerate_tensor_placements(
            tensor, row_col_reference_domain()
        )
        selected = next(
            placement for placement in placements
            if placement.storage_domain == "all-core-rsram"
            and thaw(placement.placement.attributes)["axis_bindings"]
            == {"col": "M", "row": "M"}
        )
        self.assertEqual(selected.local_shape, (("M", 2), ("N", 64)))
        self.assertEqual(selected.local_bytes, 256)
        self.assertEqual(selected.replication_axes, ())

    def test_unbound_physical_axis_is_replication(self):
        tensor = TensorSpec("c", (("M", 32), ("N", 64)), "bf16")
        placements = enumerate_tensor_placements(
            tensor, row_col_reference_domain()
        )
        selected = next(
            placement for placement in placements
            if placement.storage_domain == "all-core-rsram"
            and thaw(placement.placement.attributes)["axis_bindings"]
            == {"row": "M"}
        )
        self.assertEqual(selected.local_shape, (("M", 8), ("N", 64)))
        self.assertEqual(selected.replication_axes, ("col",))

    def test_ragged_shapes_use_tilelang_ceiling_rounded_local_slots(self):
        tensor = TensorSpec("c", (("M", 6), ("N", 8)), "bf16")
        placements = enumerate_tensor_placements(
            tensor, row_col_reference_domain()
        )
        all_core = tuple(
            placement for placement in placements
            if placement.storage_domain == "all-core-rsram"
        )
        self.assertEqual(len(all_core), 11)
        mesh_line_m = next(
            placement for placement in all_core
            if thaw(placement.placement.attributes)["mesh_as_line_axis"] == "M"
        )
        self.assertEqual(mesh_line_m.local_shape, (("M", 1), ("N", 8)))

    def test_capacity_filters_oversized_local_shard(self):
        hardware = HardwarePlacementDomain(
            "tiny",
            (PhysicalAxisSpec("row", 2),),
            (StorageDomainSpec(
                "tiny-rsram", "rsram", "all", ("row",),
                ("row_major",), 16,
            ),),
        )
        tensor = TensorSpec("x", (("M", 8), ("N", 8)), "bf16")
        self.assertEqual(enumerate_tensor_placements(tensor, hardware), ())


if __name__ == "__main__":
    unittest.main()
