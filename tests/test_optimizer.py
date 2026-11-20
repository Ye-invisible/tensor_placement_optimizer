import unittest

from tensor_placement_optimizer.backends import AnalyticalCostModel
from tensor_placement_optimizer.io import parse_problem
from tensor_placement_optimizer.model import Placement
from tensor_placement_optimizer.optimizer import optimize


def _placement(name):
    return Placement("test", name)


class OptimizerTests(unittest.TestCase):
    def test_dp_keeps_the_globally_better_intermediate_placement(self):
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 4}, "dtype": "bf16"},
                {"id": "mid", "shape": {"M": 4}, "dtype": "bf16"},
                {"id": "out", "shape": {"M": 4}, "dtype": "bf16"},
            ],
            "kernels": [
                {"id": "a", "operation": "a", "inputs": ["x"], "outputs": ["mid"],
                 "attributes": {"base_latency_ns": 10, "conversion_latency_ns": 4}},
                {"id": "b", "operation": "b", "inputs": ["mid"], "outputs": ["out"],
                 "attributes": {"base_latency_ns": 10, "conversion_latency_ns": 4}},
            ],
            "graph_inputs": ["x"],
            "graph_outputs": ["out"],
            "initial_placements": {
                "x": {"backend": "test", "kind": "p0"},
            },
        })
        result = optimize(problem, AnalyticalCostModel((_placement("p0"), _placement("p1"))))
        self.assertEqual(result.total_latency_ns, 20)
        self.assertEqual(dict(result.final_placements)["out"], _placement("p0"))
        self.assertEqual(result.stats.expanded, 6)
    def test_dead_inputs_are_removed_from_the_dp_state(self):
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "out", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [
                {"id": "a", "operation": "a", "inputs": ["x"], "outputs": ["out"]},
            ],
            "graph_inputs": ["x"],
            "graph_outputs": ["out"],
            "initial_placements": {"x": {"backend": "test", "kind": "p0"}},
        })
        result = optimize(problem, AnalyticalCostModel((_placement("p0"),)))
        self.assertEqual(tuple(tensor for tensor, _ in result.final_placements), ("out",))


if __name__ == "__main__":
    unittest.main()

