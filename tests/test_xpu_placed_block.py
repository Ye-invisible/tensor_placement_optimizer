from pathlib import Path
import sys
import unittest
from unittest import mock

from tensor_placement_optimizer.backends import XpuBackendConfig
from tensor_placement_optimizer.backends.xpu.placed_block import (
    XpuPlacedBlockProvider,
)
from tensor_placement_optimizer.backends.xpu.semantic import build_semantic_program
from tensor_placement_optimizer.model import (
    KernelSpec, OptimizationProblem, TensorSpec, freeze, thaw,
)
from tensor_placement_optimizer.physical_domain import (
    EnumeratedPhysicalPlacementDomainProvider, row_col_reference_domain,
)
from tensor_placement_optimizer.physical_dp import optimize_physical_placements


ROOT = Path(__file__).resolve().parents[1]
XPU_ROOT = ROOT / "third_party" / "xpu-simulator"


class XpuPlacedBlockProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(XPU_ROOT))
        cls.tensors = {
            tensor.id: tensor for tensor in (
                TensorSpec("x", (("M", 32), ("K", 32)), "bf16"),
                TensorSpec(
                    "weight", (("N", 32), ("K", 32)), "bf16", "parameter"
                ),
                TensorSpec(
                    "output", (("M", 32), ("N", 32)), "bf16", "intermediate"
                ),
                TensorSpec(
                    "next", (("M", 32), ("N", 32)), "bf16", "output"
                ),
            )
        }
        cls.producer = KernelSpec(
            "region_0", "matmul", ("x", "weight"), ("output",),
            freeze({"segment_index": 0}),
        )
        cls.consumer = KernelSpec(
            "region_1", "silu", ("output",), ("next",),
            freeze({"segment_index": 1}),
        )
        cls.domains = EnumeratedPhysicalPlacementDomainProvider(
            row_col_reference_domain()
        )
        cls.backend = XpuPlacedBlockProvider(
            XpuBackendConfig(XPU_ROOT, "A4E"),
            (
                build_semantic_program(
                    cls.producer, cls.tensors, preserve_axis_names=True
                ),
                build_semantic_program(
                    cls.consumer, cls.tensors, preserve_axis_names=True
                ),
            ),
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

    def test_all_domain_placements_encode_to_public_xpu_contract(self):
        from xpu_roofline.application.placed_block_contracts import (
            PhysicalPlacement,
        )

        encoded = tuple(
            self.backend._encode(placement).xpu
            for placement in self.domains.placements_for(self.tensors["x"])
        )

        self.assertEqual(len(encoded), 11)
        self.assertTrue(all(isinstance(item, PhysicalPlacement) for item in encoded))
        self.assertTrue(any(item.owner == "all_cores" for item in encoded))
        self.assertTrue(any(item.memory == "dram" for item in encoded))

    def test_matrix_block_uses_public_result_and_evidence(self):
        inputs = {
            name: self._placement(name, "global-dram")
            for name in self.producer.inputs
        }

        results = self.backend.evaluate_fixed_inputs(
            self.producer, self.tensors, inputs, {}, inputs
        )
        feasible = tuple(result for result in results if result.feasible)

        self.assertEqual(len(feasible), 2)
        self.assertEqual({
            thaw(dict(result.output_placements)["output"].attributes)[
                "storage_domain"
            ]
            for result in feasible
        }, {"global-dram", "core0-rsram"})
        self.assertTrue(all(
            result.latency_ns > 0 and result.evidence_digest
            for result in feasible
        ))
        for result in feasible:
            metrics = thaw(result.metrics)["xpu_metrics"]
            self.assertIn("timing_summary", metrics)
            self.assertIn("cache", metrics)

    def test_input_conversion_preserves_source_and_retained_materializations(self):
        current = {
            name: self._placement(name, "global-dram")
            for name in self.producer.inputs
        }
        requested = {
            name: self._placement(name, "core0-rsram")
            for name in self.producer.inputs
        }

        result = next(
            item for item in self.backend.evaluate_fixed_inputs(
                self.producer, self.tensors, current, {}, requested
            )
            if item.feasible
        )
        artifacts = dict(result.retained_artifacts)

        self.assertIn("x", artifacts)
        self.assertIn("weight", artifacts)
        self.assertIn("retained:x", artifacts)
        self.assertIn("retained:weight", artifacts)
        self.assertEqual(
            dict(result.retained_input_placements), requested
        )

    def test_matrix_capacity_lower_bound_prunes_before_xpu_schedule(self):
        tensors = {
            tensor.id: tensor for tensor in (
                TensorSpec("activation", (("M", 128), ("K", 512)), "bf16"),
                TensorSpec(
                    "weight", (("N", 512), ("K", 512)), "bf16", "parameter"
                ),
                TensorSpec(
                    "side", (("M", 128), ("N", 512)), "bf16", "output"
                ),
                TensorSpec(
                    "result", (("M", 128), ("N", 512)), "bf16", "output"
                ),
            )
        }
        kernel = KernelSpec(
            "large_projection",
            "matmul",
            ("activation", "weight"),
            ("result",),
            freeze({"segment_index": 0}),
        )
        backend = XpuPlacedBlockProvider(
            XpuBackendConfig(XPU_ROOT, "A4E"),
            (build_semantic_program(
                kernel, tensors, preserve_axis_names=True
            ),),
            self.domains,
        )

        def placement(name, storage):
            return next(
                item for item in self.domains.placements_for(tensors[name])
                if thaw(item.attributes)["storage_domain"] == storage
            )

        current = {
            "activation": placement("activation", "core0-rsram"),
            "weight": placement("weight", "global-dram"),
            "side": placement("side", "core0-rsram"),
        }
        session = backend._session(0)
        with mock.patch.object(
            session,
            "evaluate",
            side_effect=AssertionError("XPU scheduler must not be called"),
        ):
            result, = backend.evaluate_fixed_inputs(
                kernel,
                tensors,
                current,
                {},
                {name: current[name] for name in kernel.inputs},
            )

        self.assertFalse(result.feasible)
        self.assertIn("capacity lower bound rejects candidate", result.diagnostics[0])
        self.assertIn(
            "core0-rsram requires at least 1179648 bytes > 1048576 bytes",
            result.diagnostics[0],
        )
        self.assertEqual(
            backend.statistics["capacity_lower_bound_pruned"], 11
        )

    def test_one_xpu_candidate_error_does_not_hide_a_feasible_output(self):
        tensors = {
            tensor.id: tensor for tensor in (
                TensorSpec("x", (("M", 128), ("K", 512)), "bf16"),
                TensorSpec(
                    "weight", (("N", 512), ("K", 512)), "bf16", "parameter"
                ),
                TensorSpec(
                    "side", (("M", 128), ("N", 512)), "bf16", "output"
                ),
                TensorSpec(
                    "result", (("M", 128), ("N", 512)), "bf16", "output"
                ),
            )
        }
        kernel = KernelSpec(
            "projection",
            "matmul",
            ("x", "weight"),
            ("result",),
            freeze({"segment_index": 0}),
        )
        backend = XpuPlacedBlockProvider(
            XpuBackendConfig(XPU_ROOT, "A4E"),
            (build_semantic_program(
                kernel, tensors, preserve_axis_names=True
            ),),
            self.domains,
        )

        def dram(name):
            return next(
                item for item in self.domains.placements_for(tensors[name])
                if thaw(item.attributes)["storage_domain"] == "global-dram"
            )

        current = {
            "x": dram("x"),
            "weight": dram("weight"),
            "side": dram("side"),
        }
        results = backend.evaluate_fixed_inputs(
            kernel,
            tensors,
            current,
            {},
            {name: current[name] for name in kernel.inputs},
        )
        feasible = tuple(result for result in results if result.feasible)

        self.assertTrue(feasible)
        self.assertIn(
            "global-dram",
            {
                thaw(dict(result.output_placements)["result"].attributes)[
                    "storage_domain"
                ]
                for result in feasible
            },
        )
        self.assertGreaterEqual(
            backend.statistics["backend_candidate_errors"], 1
        )

    def test_all_outputs_with_xpu_errors_quarantine_the_input_candidate(self):
        tensors = {
            tensor.id: tensor for tensor in (
                TensorSpec("x", (("M", 128), ("K", 512)), "bf16"),
                TensorSpec(
                    "weight", (("N", 512), ("K", 512)), "bf16", "parameter"
                ),
                TensorSpec(
                    "side", (("M", 128), ("N", 512)), "bf16", "output"
                ),
                TensorSpec(
                    "result", (("M", 128), ("N", 512)), "bf16", "output"
                ),
            )
        }
        kernel = KernelSpec(
            "projection",
            "matmul",
            ("x", "weight"),
            ("result",),
            freeze({"segment_index": 0}),
        )
        backend = XpuPlacedBlockProvider(
            XpuBackendConfig(XPU_ROOT, "A4E"),
            (build_semantic_program(
                kernel, tensors, preserve_axis_names=True
            ),),
            self.domains,
        )

        def placement(name, storage):
            return next(
                item for item in self.domains.placements_for(tensors[name])
                if thaw(item.attributes)["storage_domain"] == storage
            )

        current = {
            "x": placement("x", "global-dram"),
            "weight": placement("weight", "global-dram"),
            "side": placement("side", "global-dram"),
        }
        selected = {
            "x": current["x"],
            "weight": placement("weight", "core0-rsram"),
        }
        result, = backend.evaluate_fixed_inputs(
            kernel, tensors, current, {}, selected
        )

        self.assertFalse(result.feasible)
        self.assertTrue(all(
            message.startswith("backend-error quarantined:")
            for message in result.diagnostics
        ))
        self.assertGreaterEqual(
            backend.statistics["backend_candidate_errors"], 1
        )

    def test_cross_block_custody_reaches_the_consumer(self):
        initial = {
            name: self._placement(name, "global-dram")
            for name in self.producer.inputs
        }
        produced = next(
            result for result in self.backend.evaluate_fixed_inputs(
                self.producer, self.tensors, initial, {}, initial
            )
            if result.feasible
        )
        output_placement = dict(produced.output_placements)["output"]
        output_entry = dict(produced.retained_artifacts)["output"]
        next_core0 = self._placement("next", "core0-rsram")

        consumed = self.backend.evaluate_fixed_inputs(
            self.consumer,
            self.tensors,
            {"output": output_placement},
            {"output": output_entry},
            {"output": output_placement},
        )
        winner = next(
            result for result in consumed
            if result.feasible
            and dict(result.output_placements)["next"] == next_core0
        )

        next_entry = dict(winner.retained_artifacts)["next"]
        self.assertIsNotNone(output_entry.custody)
        self.assertIsNotNone(next_entry.custody)
        self.assertNotEqual(
            output_entry.custody.signature, next_entry.custody.signature
        )

    def test_physical_dp_runs_over_two_public_sessions(self):
        initial = tuple(
            (name, self._placement(name, "global-dram"))
            for name in self.producer.inputs
        )
        required = self._placement("next", "core0-rsram")
        problem = OptimizationProblem(
            tuple(self.tensors.values()),
            (self.producer, self.consumer),
            self.producer.inputs,
            self.consumer.outputs,
            initial,
            (("next", required),),
        )

        result = optimize_physical_placements(
            problem, self.domains, self.backend
        )

        self.assertGreater(result.total_latency_ns, 0)
        self.assertEqual(dict(result.final_placements)["next"], required)
        self.assertEqual(len(result.decisions), 2)
        self.assertTrue(all(step.evidence_digest for step in result.decisions))


if __name__ == "__main__":
    unittest.main()
