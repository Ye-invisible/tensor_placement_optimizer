import unittest

from tensor_placement_optimizer import (
    DomainAxis,
    DomainPlacementSearchSpace,
    KernelDomain,
    KernelSpec,
    OptimizationProblem,
    TensorAccess,
    TensorSpec,
    domain_placement,
    optimize,
    parse_domain_placement,
)
from tensor_placement_optimizer.backends import DomainAnalyticalCostModel
from tensor_placement_optimizer.model import freeze, thaw


class DomainPlacementTests(unittest.TestCase):
    def test_matmul_binding_projects_joint_tensor_placements(self):
        tensors = {
            tensor.id: tensor for tensor in (
                TensorSpec("x", (("M", 64), ("K", 128)), "bf16"),
                TensorSpec("w", (("K", 128), ("N", 96)), "bf16", "parameter"),
                TensorSpec("y", (("M", 64), ("N", 96)), "bf16"),
            )
        }
        kernel = KernelSpec("mm", "matmul", ("x", "w"), ("y",))
        domain = KernelDomain(
            (
                DomainAxis("M"),
                DomainAxis("N"),
                DomainAxis("K", "reduction"),
            ),
            (
                TensorAccess("x", (("M", "M"), ("K", "K"))),
                TensorAccess("w", (("K", "K"), ("N", "N"))),
                TensorAccess("y", (("M", "M"), ("N", "N"))),
            ),
        )
        space = DomainPlacementSearchSpace({"mm": domain})
        replicated = {
            name: domain_placement(tensor) for name, tensor in tensors.items()
            if name in kernel.inputs
        }

        transitions = space.transition_candidates(kernel, tensors, replicated)

        self.assertEqual(len(transitions), 16)
        mn = next(
            transition for transition in transitions
            if thaw(transition.binding)["bindings"]
            == [
                {"domain_axis": "M", "physical_axis": "row"},
                {"domain_axis": "N", "physical_axis": "col"},
            ]
        )
        self.assertEqual(
            parse_domain_placement(dict(mn.required_inputs)["x"])["axis_bindings"],
            (("row", "M"),),
        )
        self.assertEqual(
            parse_domain_placement(dict(mn.required_inputs)["w"])["axis_bindings"],
            (("col", "N"),),
        )
        self.assertEqual(
            parse_domain_placement(dict(mn.produced_outputs)["y"])["axis_bindings"],
            (("row", "M"), ("col", "N")),
        )

    def test_reduction_binding_produces_partial_output(self):
        tensors = {
            tensor.id: tensor for tensor in (
                TensorSpec("x", (("M", 64), ("K", 128)), "bf16"),
                TensorSpec("w", (("K", 128), ("N", 96)), "bf16"),
                TensorSpec("y", (("M", 64), ("N", 96)), "bf16"),
            )
        }
        kernel = KernelSpec("mm", "matmul", ("x", "w"), ("y",))
        space = DomainPlacementSearchSpace({"mm": KernelDomain(
            (DomainAxis("M"), DomainAxis("N"), DomainAxis("K", "reduction")),
            (
                TensorAccess("x", (("M", "M"), ("K", "K"))),
                TensorAccess("w", (("K", "K"), ("N", "N"))),
                TensorAccess("y", (("M", "M"), ("N", "N"))),
            ),
        )}, physical_axes=("row",))

        transition = next(
            item for item in space.transition_candidates(
                kernel, tensors,
                {name: domain_placement(tensors[name]) for name in kernel.inputs},
            )
            if thaw(item.binding)["bindings"] == [
                {"domain_axis": "K", "physical_axis": "row"}
            ]
        )

        self.assertEqual(
            parse_domain_placement(dict(transition.required_inputs)["x"])["axis_bindings"],
            (("row", "K"),),
        )
        self.assertEqual(
            parse_domain_placement(dict(transition.required_inputs)["w"])["axis_bindings"],
            (("row", "K"),),
        )
        self.assertEqual(
            parse_domain_placement(dict(transition.produced_outputs)["y"])["partial"],
            (("row", "sum"),),
        )

    def test_dp_chooses_globally_better_boundary_placement(self):
        x = TensorSpec("x", (("M", 64),), "bf16")
        middle = TensorSpec("middle", (("M", 64),), "bf16")
        output = TensorSpec("output", (("M", 64),), "bf16", "output")
        first = KernelSpec(
            "first", "pointwise", ("x",), ("middle",),
            freeze({
                "base_latency_ns": 100,
                "per_physical_axis_saving_ns": 30,
                "conversion_latency_ns": 10,
            }),
        )
        second = KernelSpec(
            "second", "pointwise", ("middle",), ("output",),
            freeze({
                "base_latency_ns": 100,
                "per_physical_axis_saving_ns": 30,
                "conversion_latency_ns": 10,
            }),
        )
        domains = {
            "first": KernelDomain(
                (DomainAxis("M"),),
                (TensorAccess("x", (("M", "M"),)),
                 TensorAccess("middle", (("M", "M"),))),
            ),
            "second": KernelDomain(
                (DomainAxis("M"),),
                (TensorAccess("middle", (("M", "M"),)),
                 TensorAccess("output", (("M", "M"),))),
            ),
        }
        replicated_x = domain_placement(x)
        replicated_output = domain_placement(output)
        problem = OptimizationProblem(
            (x, middle, output),
            (first, second),
            ("x",),
            ("output",),
            (("x", replicated_x),),
            (("output", replicated_output),),
        )

        result = optimize(
            problem,
            DomainAnalyticalCostModel(),
            DomainPlacementSearchSpace(domains),
        )

        self.assertEqual(result.total_latency_ns, 160)
        first_decision, second_decision = result.decisions
        self.assertEqual(
            parse_domain_placement(
                dict(first_decision.output_placements)["middle"]
            )["axis_bindings"],
            (("row", "M"), ("col", "M")),
        )
        self.assertEqual(second_decision.preparation_latency_ns, 10)
        self.assertEqual(
            dict(second_decision.output_placements)["output"], replicated_output
        )


if __name__ == "__main__":
    unittest.main()
