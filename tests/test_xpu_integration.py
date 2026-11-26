from pathlib import Path
import unittest

from tensor_placement_optimizer.backends import XpuBackendConfig, XpuCostModel
from tensor_placement_optimizer.backends.xpu.placement import (
    dram_placement,
    rsram_core0_placement,
    rsram_core_sharded_placement,
)
from tensor_placement_optimizer.io import parse_problem
from tensor_placement_optimizer.model import TensorSpec, thaw
from tensor_placement_optimizer.optimizer import optimize


ROOT = Path(__file__).resolve().parents[1]
XPU_ROOT = ROOT / "third_party" / "xpu-simulator"


class XpuIntegrationTests(unittest.TestCase):
    def test_real_bf16_dense_dram_transition(self):
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 32, "K": 32}, "dtype": "bf16"},
                {
                    "id": "weight",
                    "shape": {"N": 32, "K": 32},
                    "dtype": "bf16",
                    "role": "parameter",
                },
                {
                    "id": "output",
                    "shape": {"M": 32, "N": 32},
                    "dtype": "bf16",
                    "role": "output",
                },
            ],
            "kernels": [{
                "id": "projection",
                "operation": "matmul",
                "inputs": ["x", "weight"],
                "outputs": ["output"],
            }],
            "graph_inputs": ["x", "weight"],
            "graph_outputs": ["output"],
            "initial_placements": {
                "x": dram_placement().to_dict(),
                "weight": dram_placement().to_dict(),
            },
        })
        backend = XpuCostModel(XpuBackendConfig(XPU_ROOT, "A4E"))

        result = optimize(problem, backend)

        self.assertGreater(result.total_latency_ns, 0)
        self.assertEqual(
            dict(result.final_placements)["output"],
            rsram_core_sharded_placement(),
        )
        self.assertEqual(result.stats.expanded, 3)
        decision, = result.decisions
        metrics = thaw(decision.metrics)
        self.assertEqual(metrics["hardware_id"], "A4E")
        self.assertEqual(metrics["scheduler"], "greedy")
        self.assertEqual(metrics["recipe_plans_scheduled"], 2)
        self.assertEqual(decision.mapping_contract_id, "axis-binding-transition")
        self.assertEqual(metrics["selected_recipe_plan"], "dense-batch-shard")
        self.assertTrue(metrics["selected_recipes"])
        self.assertEqual(len(decision.evidence_digest), 64)

        kernel, = problem.kernels
        inputs = dict(problem.initial_placements)
        requested = {"output": dram_placement()}
        first = backend.evaluate(kernel, problem.tensors_by_id, inputs, {}, requested)
        second = backend.evaluate(kernel, problem.tensors_by_id, inputs, {}, requested)
        self.assertIs(first, second)
        self.assertGreaterEqual(backend.statistics["evaluation_cache_hits"], 1)
        self.assertGreaterEqual(backend.statistics["evaluation_cache_misses"], 1)

        sharded = backend.evaluate(
            kernel,
            problem.tensors_by_id,
            inputs,
            {},
            {"output": rsram_core_sharded_placement()},
        )
        artifact = dict(sharded.output_artifacts)["output"]
        self.assertEqual(len(artifact.resident_bytes), 16)
        self.assertEqual({extent for _memory, extent in artifact.resident_bytes}, {128})

        rsram_inputs = {**inputs, "x": rsram_core0_placement()}
        rsram_result = backend.evaluate(
            kernel, problem.tensors_by_id, rsram_inputs, {}, requested
        )
        self.assertTrue(rsram_result.feasible, rsram_result.diagnostics)
        self.assertLess(rsram_result.latency_ns, first.latency_ns)
        rsram_metrics = thaw(rsram_result.metrics)
        self.assertEqual(rsram_metrics["recipe_plans_scheduled"], 1)
        self.assertEqual(rsram_metrics["selected_recipe_plan"], "dense-core0")

    def test_search_space_is_independent_of_operation_support(self):
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 32, "K": 32}, "dtype": "bf16"},
                {"id": "output", "shape": {"M": 32, "K": 32}, "dtype": "bf16"},
            ],
            "kernels": [{
                "id": "activation",
                "operation": "rms_norm",
                "inputs": ["x"],
                "outputs": ["output"],
            }],
            "graph_inputs": ["x"],
            "graph_outputs": ["output"],
            "initial_placements": {"x": dram_placement().to_dict()},
        })
        backend = XpuCostModel(XpuBackendConfig(XPU_ROOT, "A4E"))
        kernel, = problem.kernels

        candidates = backend.search_space.transition_candidates(
            kernel,
            problem.tensors_by_id,
            dict(problem.initial_placements),
        )

        self.assertEqual(len(candidates), 9)
        result = backend.evaluate(
            kernel,
            problem.tensors_by_id,
            dict(problem.initial_placements),
            {},
            dict(candidates[0].produced_outputs),
        )
        self.assertFalse(result.feasible)
        self.assertIn("unsupported XPU operation", result.diagnostics[0])

    def test_live_state_capacity_counts_local_and_sharded_residents(self):
        backend = XpuCostModel(XpuBackendConfig(XPU_ROOT, "A4E"))
        tensor = TensorSpec("large", (("M", 1024), ("H", 1024)), "bf16")
        tensors = {tensor.id: tensor}

        self.assertFalse(backend.validate_live_state(
            tensors, {tensor.id: rsram_core0_placement()}, {},
        ))
        self.assertTrue(backend.validate_live_state(
            tensors, {tensor.id: rsram_core_sharded_placement()}, {},
        ))

    def test_dense_gelu_dense_runs_through_one_backend_contract(self):
        tensors = [
            {"id": "x", "shape": {"M": 32, "K": 32}, "dtype": "bf16"},
            {
                "id": "up_weight", "shape": {"N": 32, "K": 32},
                "dtype": "bf16", "role": "parameter",
            },
            {"id": "hidden", "shape": {"M": 32, "N": 32}, "dtype": "bf16"},
            {"id": "activated", "shape": {"M": 32, "N": 32}, "dtype": "bf16"},
            {
                "id": "down_weight", "shape": {"N": 32, "K": 32},
                "dtype": "bf16", "role": "parameter",
            },
            {
                "id": "output", "shape": {"M": 32, "N": 32},
                "dtype": "bf16", "role": "output",
            },
        ]
        problem = parse_problem({
            "schema_version": 1,
            "tensors": tensors,
            "kernels": [
                {
                    "id": "up", "operation": "matmul",
                    "inputs": ["x", "up_weight"], "outputs": ["hidden"],
                },
                {
                    "id": "activation", "operation": "gelu",
                    "inputs": ["hidden"], "outputs": ["activated"],
                },
                {
                    "id": "down", "operation": "matmul",
                    "inputs": ["activated", "down_weight"], "outputs": ["output"],
                },
            ],
            "graph_inputs": ["x", "up_weight", "down_weight"],
            "graph_outputs": ["output"],
            "initial_placements": {
                name: dram_placement().to_dict()
                for name in ("x", "up_weight", "down_weight")
            },
        })
        backend = XpuCostModel(XpuBackendConfig(XPU_ROOT, "A4E"))

        result = optimize(problem, backend)

        self.assertGreater(result.total_latency_ns, 0)
        self.assertEqual(tuple(item.kernel_id for item in result.decisions), (
            "up", "activation", "down",
        ))
        self.assertTrue(all(item.evidence_digest for item in result.decisions))
        self.assertGreater(result.stats.peak_labels, 1)
        self.assertEqual(result.total_latency_ns, 419)
        self.assertTrue(all(
            placement == rsram_core_sharded_placement()
            for item in result.decisions for _tensor_id, placement in item.output_placements
        ))


if __name__ == "__main__":
    unittest.main()
