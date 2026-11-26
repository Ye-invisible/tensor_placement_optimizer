from pathlib import Path
import unittest

from tensor_placement_optimizer.backends import AxisAnalyticalCostModel, axis_placement
from tensor_placement_optimizer.io import load_problem
from tensor_placement_optimizer.optimizer import optimize


ROOT = Path(__file__).resolve().parents[1]


class InputPreparationDpTests(unittest.TestCase):
    def test_all_gather_once_is_reused_by_later_consumer(self):
        problem = load_problem(ROOT / "examples" / "axis_allgather_reuse.yaml")

        result = optimize(problem, AxisAnalyticalCostModel())

        self.assertEqual(result.total_latency_ns, 70)
        first, second = result.decisions
        self.assertEqual(first.preparation_latency_ns, 30)
        self.assertEqual(second.preparation_latency_ns, 0)
        self.assertEqual(
            dict(first.prepared_input_placements)["shared"], axis_placement((None, None))
        )
        self.assertEqual(
            dict(second.input_placements)["shared"], axis_placement((None, None))
        )


if __name__ == "__main__":
    unittest.main()
