import unittest

from tensor_placement_optimizer.fixed_baseline import (
    FixedPlacementStep, execute_fixed_placement_plan,
)
from tensor_placement_optimizer.io import parse_problem
from tensor_placement_optimizer.model import PhysicalKernelCostResult, Placement


def _placement(name):
    return Placement("fixed-baseline-test", name)


class FixedPlacementBaselineTests(unittest.TestCase):
    def test_executes_exact_manual_path_and_carries_artifact(self):
        p0, p1 = _placement("p0"), _placement("p1")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "h", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "y", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [
                {"id": "produce", "operation": "produce", "inputs": ["x"],
                 "outputs": ["h"]},
                {"id": "consume", "operation": "consume", "inputs": ["h"],
                 "outputs": ["y"]},
            ],
            "graph_inputs": ["x"],
            "graph_outputs": ["y"],
            "initial_placements": {"x": p0.to_dict()},
        })
        proof = object()

        class Cost:
            def evaluate_fixed_inputs(
                self, kernel, tensors, inventory, artifacts, requested,
            ):
                if kernel.id == "produce":
                    self.assertEqual(requested, {"x": p1})
                    return (PhysicalKernelCostResult(
                        True, 7, (("h", p1),), (("h", proof),),
                        retained_input_placements=(("x", p0),),
                    ),)
                self.assertIs(artifacts["h"], proof)
                self.assertEqual(inventory["h"], p1)
                return (PhysicalKernelCostResult(
                    True, 2, (("y", p0),),
                    retained_input_placements=(("h", p1),),
                ),)

            assertEqual = unittest.TestCase().assertEqual
            assertIs = unittest.TestCase().assertIs

        result = execute_fixed_placement_plan(
            problem,
            Cost(),
            (
                FixedPlacementStep("produce", (("x", p1),), (("h", p1),)),
                FixedPlacementStep("consume", (("h", p1),), (("y", p0),)),
            ),
        )

        self.assertEqual(result.total_latency_ns, 9)
        self.assertEqual([step.latency_ns for step in result.steps], [7, 2])
        self.assertEqual(dict(result.final_inventory)["y"], p0)

    def test_rejects_plan_that_omits_kernel_input(self):
        p0 = _placement("p0")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "y", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [{"id": "k", "operation": "k", "inputs": ["x"],
                         "outputs": ["y"]}],
            "graph_inputs": ["x"],
            "graph_outputs": ["y"],
            "initial_placements": {"x": p0.to_dict()},
        })

        with self.assertRaisesRegex(ValueError, "inputs must exactly match"):
            execute_fixed_placement_plan(
                problem,
                object(),
                (FixedPlacementStep("k", (), (("y", p0),)),),
            )


if __name__ == "__main__":
    unittest.main()
