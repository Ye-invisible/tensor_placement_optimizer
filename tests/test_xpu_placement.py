import unittest

from tensor_placement_optimizer.backends.xpu.placement import (
    LocalFormat,
    MemoryPlacement,
    ShardingSpec,
    XpuPlacementSpec,
    dram_placement,
    parse_placement,
    rsram_core0_placement,
    rsram_mesh_placement,
)
from tensor_placement_optimizer.model import TensorSpec


class XpuPlacementTests(unittest.TestCase):
    def setUp(self):
        self.tensor = TensorSpec("x", (("M", 32), ("H", 64)), "bf16")

    def test_validated_placement_has_three_orthogonal_dimensions(self):
        spec = parse_placement(dram_placement(2), self.tensor)

        self.assertEqual(spec.memory, MemoryPlacement("dram", "global"))
        self.assertEqual(spec.sharding, ShardingSpec((None, None), (None, None)))
        self.assertEqual(spec.local_format, LocalFormat("row_major"))
        self.assertEqual(spec.to_placement(), dram_placement(2))

    def test_memory_owner_is_part_of_placement_identity(self):
        self.assertNotEqual(dram_placement(2), rsram_core0_placement(2))

    def test_sharding_tuple_must_match_tensor_rank(self):
        invalid = XpuPlacementSpec(
            MemoryPlacement("dram", "global"),
            ShardingSpec((None,), (None,)),
            LocalFormat("row_major"),
        ).to_placement()

        with self.assertRaisesRegex(ValueError, "tensor rank"):
            parse_placement(invalid, self.tensor)

    def test_one_core_mesh_axis_cannot_shard_two_tensor_axes(self):
        invalid = XpuPlacementSpec(
            MemoryPlacement("rsram", "all_cores"),
            ShardingSpec((None, None), ("x", "x")),
            LocalFormat("row_major"),
        ).to_placement()

        with self.assertRaisesRegex(ValueError, "cannot shard multiple"):
            parse_placement(invalid, self.tensor)

    def test_partial_state_changes_placement_identity(self):
        complete = XpuPlacementSpec(
            MemoryPlacement("rsram", "all_cores"),
            ShardingSpec((None, None), ("y", "x"), None),
            LocalFormat("row_major"),
        ).to_placement()
        partial = XpuPlacementSpec(
            MemoryPlacement("rsram", "all_cores"),
            ShardingSpec((None, None), ("y", "x"), "sum:x"),
            LocalFormat("row_major"),
        ).to_placement()

        self.assertNotEqual(complete, partial)

    def test_row_col_bindings_encode_mesh_axes_and_replication(self):
        two_dimensional = parse_placement(
            rsram_mesh_placement(2, {"row": 0, "col": 1}), self.tensor
        )
        row_only = parse_placement(
            rsram_mesh_placement(2, {"row": 0}), self.tensor
        )
        flattened = parse_placement(
            rsram_mesh_placement(2, {"row": 0, "col": 0}), self.tensor
        )

        self.assertEqual(two_dimensional.sharding.core_placement, ("y", "x"))
        self.assertEqual(row_only.sharding.core_placement, ("y", None))
        self.assertEqual(flattened.sharding.core_placement, ("core", None))


if __name__ == "__main__":
    unittest.main()
