from pathlib import Path
import sys
import unittest

from tensor_placement_optimizer.backends.xpu import (
    XpuBackendConfig, XpuPhysicalCostModel,
)
from tensor_placement_optimizer.backends.xpu.semantic import build_semantic_program
from tensor_placement_optimizer.model import (
    KernelSpec, OptimizationProblem, TensorSpec, freeze, thaw,
)
from tensor_placement_optimizer.physical_dp import optimize_physical_placements
from tensor_placement_optimizer.physical_domain import (
    EnumeratedPhysicalPlacementDomainProvider, row_col_reference_domain,
)


ROOT = Path(__file__).resolve().parents[1]
XPU_ROOT = ROOT / "third_party" / "xpu-simulator"


class XpuPhysicalAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(XPU_ROOT))
        cls.tensors = {
            tensor.id: tensor for tensor in (
                TensorSpec("x", (("M", 32), ("K", 32)), "bf16"),
                TensorSpec(
                    "weight", (("N", 32), ("K", 32)), "bf16", "parameter"
                ),
                TensorSpec("output", (("M", 32), ("N", 32)), "bf16", "output"),
            )
        }
        cls.kernel = KernelSpec(
            "region_0", "matmul", ("x", "weight"), ("output",),
            freeze({"segment_index": 0}),
        )
        cls.semantic = build_semantic_program(cls.kernel, cls.tensors)
        cls.domains = EnumeratedPhysicalPlacementDomainProvider(
            row_col_reference_domain()
        )
        cls.backend = XpuPhysicalCostModel(
            XpuBackendConfig(XPU_ROOT, "A4E"),
            (cls.semantic,),
            cls.domains,
        )

    def _placement(self, tensor_id, storage_domain, bindings=None):
        return next(
            placement for placement in self.domains.placements_for(
                self.tensors[tensor_id]
            )
            if thaw(placement.attributes)["storage_domain"] == storage_domain
            and (bindings is None
                 or thaw(placement.attributes)["axis_bindings"] == bindings)
        )

    def test_cut_region_and_fixed_physical_inputs_run_through_xpu(self):
        inputs = {
            name: self._placement(name, "global-dram")
            for name in self.kernel.inputs
        }

        results = self.backend.evaluate_fixed_inputs(
            self.kernel, self.tensors, inputs, {}, inputs
        )

        feasible = tuple(result for result in results if result.feasible)
        self.assertGreaterEqual(len(feasible), 2)
        self.assertTrue(all(result.latency_ns > 0 for result in feasible))
        output_states = {
            thaw(dict(result.output_placements)["output"].attributes)[
                "storage_domain"
            ]
            for result in feasible
        }
        self.assertIn("global-dram", output_states)
        self.assertIn("all-core-rsram", output_states)
        self.assertTrue(all(result.evidence_digest for result in feasible))
        sharded = next(
            result for result in feasible
            if thaw(dict(result.output_placements)["output"].attributes)[
                "storage_domain"
            ] == "all-core-rsram"
        )
        self.assertIn(
            thaw(sharded.metrics)["xpu_metrics"]["selected_recipe_plan"],
            {"dense-batch-shard", "dense-query-shard"},
        )

    def test_unrepresentable_input_fails_closed(self):
        row_sharded = self._placement(
            "x", "all-core-rsram", {"row": "M"}
        )
        inputs = {
            "x": row_sharded,
            "weight": self._placement("weight", "global-dram"),
        }

        result, = self.backend.evaluate_fixed_inputs(
            self.kernel, self.tensors, inputs, {}, inputs
        )

        self.assertFalse(result.feasible)
        self.assertIn("not representable", result.diagnostics[0])

    def test_dram_sources_can_feed_requested_core0_inputs(self):
        current = {
            name: self._placement(name, "global-dram")
            for name in self.kernel.inputs
        }
        requested = {
            name: self._placement(name, "core0-rsram")
            for name in self.kernel.inputs
        }

        results = self.backend.evaluate_fixed_inputs(
            self.kernel, self.tensors, current, {}, requested
        )

        feasible = tuple(result for result in results if result.feasible)
        self.assertTrue(feasible)
        self.assertTrue(all(result.latency_ns > 0 for result in feasible))
        self.assertTrue(all(
            dict(result.retained_input_placements) == current
            for result in feasible
        ))
        self.assertTrue(all(
            thaw(result.metrics)["xpu_metrics"]["selected_recipe_plan"]
            == "dense-core0"
            for result in feasible
        ))

    def test_physical_dp_consumes_xpu_output_placement_results(self):
        initial = tuple(
            (name, self._placement(name, "global-dram"))
            for name in self.kernel.inputs
        )
        required_output = self._placement("output", "global-dram")
        problem = OptimizationProblem(
            tuple(self.tensors.values()),
            (self.kernel,),
            self.kernel.inputs,
            self.kernel.outputs,
            initial,
            (("output", required_output),),
        )

        result = optimize_physical_placements(
            problem, self.domains, self.backend
        )

        self.assertGreater(result.total_latency_ns, 0)
        self.assertEqual(
            dict(result.final_placements)["output"], required_output
        )
        input_space = 1
        for tensor_id in self.kernel.inputs:
            input_space *= len(self.domains.placements_for(
                self.tensors[tensor_id]
            ))
        self.assertEqual(result.stats.input_combinations, input_space)
        self.assertEqual(result.stats.cost_queries, input_space)
        self.assertGreater(result.stats.infeasible_queries, 0)
        self.assertLess(result.stats.infeasible_queries, input_space - 1)
        self.assertGreaterEqual(result.stats.feasible_results, 2)


if __name__ == "__main__":
    unittest.main()
