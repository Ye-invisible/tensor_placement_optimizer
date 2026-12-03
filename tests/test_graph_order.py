import unittest

from tensor_placement_optimizer.graph_order import stable_topological_kernels
from tensor_placement_optimizer.model import (
    KernelSpec, OptimizationProblem, PhysicalKernelCostResult, Placement,
    TensorSpec,
)
from tensor_placement_optimizer.physical_dp import optimize_physical_placements


P = Placement("test", "p")


def problem(kernels, *, graph_inputs=("x",), graph_outputs=("y",)):
    tensor_names = {"x", "y"}
    for kernel in kernels:
        tensor_names.update(kernel.inputs)
        tensor_names.update(kernel.outputs)
    tensors = tuple(
        TensorSpec(name, (("M", 1),), "bf16")
        for name in sorted(tensor_names)
    )
    return OptimizationProblem(
        tensors,
        tuple(kernels),
        tuple(graph_inputs),
        tuple(graph_outputs),
        tuple((name, P) for name in graph_inputs),
    )


class StableTopologicalKernelTests(unittest.TestCase):
    def test_unordered_diamond_uses_stable_ready_order(self):
        root = KernelSpec("root", "op", ("x",), ("a",))
        left = KernelSpec("left", "op", ("a",), ("b",))
        right = KernelSpec("right", "op", ("a",), ("c",))
        join = KernelSpec("join", "op", ("b", "c"), ("y",))
        graph = problem((join, right, root, left))

        ordered = stable_topological_kernels(graph)

        self.assertEqual(
            tuple(kernel.id for kernel in ordered),
            ("root", "right", "left", "join"),
        )

    def test_cycle_is_rejected(self):
        first = KernelSpec("first", "op", ("b",), ("a",))
        second = KernelSpec("second", "op", ("a",), ("b",))
        graph = problem(
            (first, second), graph_inputs=("x",), graph_outputs=("a",)
        )

        with self.assertRaisesRegex(ValueError, "contains a cycle"):
            stable_topological_kernels(graph)

    def test_missing_producer_is_rejected(self):
        graph = problem((
            KernelSpec("consumer", "op", ("missing",), ("y",)),
        ))

        with self.assertRaisesRegex(ValueError, "without a graph input or producer"):
            stable_topological_kernels(graph)

    def test_multiple_producers_are_rejected(self):
        graph = problem((
            KernelSpec("first", "op", ("x",), ("a",)),
            KernelSpec("second", "op", ("x",), ("a",)),
            KernelSpec("consumer", "op", ("a",), ("y",)),
        ))

        with self.assertRaisesRegex(ValueError, "multiple producers"):
            stable_topological_kernels(graph)

    def test_physical_dp_executes_unordered_dag_serially(self):
        root = KernelSpec("root", "op", ("x",), ("a",))
        left = KernelSpec("left", "op", ("a",), ("b",))
        right = KernelSpec("right", "op", ("a",), ("c",))
        join = KernelSpec("join", "op", ("b", "c"), ("y",))
        graph = problem((join, right, root, left))

        class Domains:
            @staticmethod
            def placements_for(_tensor):
                return (P,)

        class CostModel:
            @staticmethod
            def evaluate_fixed_inputs(
                kernel, _tensors, _inventory, _artifacts, selected,
            ):
                return (PhysicalKernelCostResult(
                    True,
                    1,
                    tuple((name, P) for name in kernel.outputs),
                    retained_input_placements=tuple(sorted(selected.items())),
                ),)

        result = optimize_physical_placements(
            graph, Domains(), CostModel()
        )

        self.assertEqual(result.total_latency_ns, 4)
        self.assertEqual(
            tuple(decision.kernel_id for decision in result.decisions),
            ("root", "right", "left", "join"),
        )


if __name__ == "__main__":
    unittest.main()
