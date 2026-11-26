import unittest

from tensor_placement_optimizer.backends import AnalyticalCostModel
from tensor_placement_optimizer.io import parse_problem
from tensor_placement_optimizer.model import (
    BoundaryCandidate, Placement, PlacementTransition, TransitionCost,
)
from tensor_placement_optimizer.optimizer import optimize


def _placement(name):
    return Placement("test", name)


class OptimizerTests(unittest.TestCase):
    def test_search_space_is_independent_from_cost_model_mapping(self):
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "out", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [{
                "id": "op", "operation": "op", "inputs": ["x"],
                "outputs": ["out"],
            }],
            "graph_inputs": ["x"],
            "graph_outputs": ["out"],
            "initial_placements": {"x": {"backend": "test", "kind": "p0"}},
        })

        class IndependentSpace:
            identity = "independent-space"

            def transition_candidates(self, kernel, tensors, inputs):
                return (PlacementTransition(
                    tuple(inputs.items()), (("out", _placement("p1")),)
                ),)

        class FixedBoundaryCost:
            identity = "fixed-boundary-cost"

            def evaluate(self, kernel, tensors, inputs, artifacts, outputs):
                return TransitionCost(True, 7, tuple(outputs.items()))

        result = optimize(problem, FixedBoundaryCost(), IndependentSpace())

        self.assertEqual(result.total_latency_ns, 7)
        self.assertEqual(dict(result.final_placements)["out"], _placement("p1"))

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

    def test_backend_generates_joint_candidates_from_current_inputs(self):
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "left", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "right", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [{
                "id": "split", "operation": "split", "inputs": ["x"],
                "outputs": ["left", "right"],
            }],
            "graph_inputs": ["x"],
            "graph_outputs": ["left", "right"],
            "initial_placements": {"x": {"backend": "test", "kind": "p0"}},
        })

        class JointBackend:
            identity = "joint-test"

            def boundary_candidates(self, kernel, tensors, input_placements):
                source = input_placements["x"]
                alternate = _placement("p1")
                return (
                    BoundaryCandidate((("left", source), ("right", source)), "co-located"),
                    BoundaryCandidate((("left", alternate), ("right", alternate)), "co-located"),
                )

            def evaluate(
                self, kernel, tensors, input_placements, input_artifacts,
                requested_output_placements,
            ):
                outputs = tuple(sorted(requested_output_placements.items()))
                return TransitionCost(True, 1, outputs)

        result = optimize(problem, JointBackend())
        self.assertEqual(result.stats.expanded, 2)
        self.assertEqual(len(result.final_placements), 2)
        self.assertEqual(
            {placement.kind for _, placement in result.final_placements},
            {"p0"},
        )

    def test_backend_artifact_follows_the_winning_label(self):
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "middle", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "output", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [
                {"id": "produce", "operation": "produce", "inputs": ["x"],
                 "outputs": ["middle"]},
                {"id": "consume", "operation": "consume", "inputs": ["middle"],
                 "outputs": ["output"]},
            ],
            "graph_inputs": ["x"],
            "graph_outputs": ["output"],
            "initial_placements": {"x": {"backend": "test", "kind": "p0"}},
        })
        artifact = object()
        testcase = self

        class ArtifactBackend:
            identity = "artifact-test"

            def boundary_candidates(self, kernel, tensors, input_placements):
                return (BoundaryCandidate(((kernel.outputs[0], _placement("p0")),)),)

            def evaluate(
                self, kernel, tensors, input_placements, input_artifacts,
                requested_output_placements,
            ):
                if kernel.id == "produce":
                    return TransitionCost(
                        True, 1, tuple(requested_output_placements.items()),
                        output_artifacts=(("middle", artifact),),
                    )
                testcase.assertIs(input_artifacts["middle"], artifact)
                return TransitionCost(
                    True, 1, tuple(requested_output_placements.items())
                )

        result = optimize(problem, ArtifactBackend())
        self.assertEqual(result.total_latency_ns, 2)

    def test_required_output_placement_filters_final_labels(self):
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "output", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [{
                "id": "produce", "operation": "produce", "inputs": ["x"],
                "outputs": ["output"],
            }],
            "graph_inputs": ["x"],
            "graph_outputs": ["output"],
            "initial_placements": {"x": {"backend": "test", "kind": "p0"}},
            "required_output_placements": {
                "output": {"backend": "test", "kind": "p1"},
            },
        })

        result = optimize(
            problem, AnalyticalCostModel((_placement("p0"), _placement("p1")))
        )

        self.assertEqual(dict(result.final_placements)["output"], _placement("p1"))

    def test_infeasible_backend_diagnostics_are_preserved(self):
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "output", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [{
                "id": "produce", "operation": "produce", "inputs": ["x"],
                "outputs": ["output"],
            }],
            "graph_inputs": ["x"],
            "graph_outputs": ["output"],
            "initial_placements": {"x": {"backend": "test", "kind": "p0"}},
        })

        class DiagnosticBackend:
            identity = "diagnostic-test"

            def boundary_candidates(self, kernel, tensors, input_placements):
                return tuple(BoundaryCandidate((("output", _placement(name)),))
                             for name in ("bad", "p0"))

            def evaluate(
                self, kernel, tensors, input_placements, input_artifacts,
                requested_output_placements,
            ):
                if requested_output_placements["output"].kind == "bad":
                    return TransitionCost(False, diagnostics=("unsupported path",))
                return TransitionCost(
                    True, 1, tuple(requested_output_placements.items())
                )

        result = optimize(problem, DiagnosticBackend())
        self.assertEqual(result.diagnostics, ("produce: unsupported path",))


if __name__ == "__main__":
    unittest.main()

