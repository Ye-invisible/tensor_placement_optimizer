import unittest

from tensor_placement_optimizer.axis_space import AxisBinding, enumerate_axis_placements


class AxisSpaceTests(unittest.TestCase):
    def test_rank_two_row_col_space_allows_shared_linear_axis(self):
        placements = enumerate_axis_placements(2, ("row", "col"))

        self.assertEqual(len(placements), 9)
        self.assertIn((), {placement.bindings for placement in placements})
        self.assertIn((
            AxisBinding("row", 0),
            AxisBinding("col", 0),
        ), {placement.bindings for placement in placements})
        self.assertIn((
            AxisBinding("row", 0),
            AxisBinding("col", 1),
        ), {placement.bindings for placement in placements})

    def test_rank_three_with_two_physical_axes_has_sixteen_mappings(self):
        placements = enumerate_axis_placements(3, ("row", "col"))
        self.assertEqual(len(placements), 16)
        self.assertTrue(all(
            len(used := tuple(
                binding.physical_axis for binding in placement.bindings
            )) == len(set(used))
            for placement in placements
        ))

    def test_invalid_axis_space_fails_closed(self):
        with self.assertRaises(ValueError):
            enumerate_axis_placements(0, ("row", "col"))
        with self.assertRaises(ValueError):
            enumerate_axis_placements(2, ("row", "row"))


if __name__ == "__main__":
    unittest.main()
