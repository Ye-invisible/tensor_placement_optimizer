from pathlib import Path
import importlib.util
import tempfile
import unittest

from tensor_placement_optimizer import load_optimization_request


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is optional")
class XpuTorchSessionTests(unittest.TestCase):
    def test_automatic_physical_segmentation_uses_cut_policy(self):
        import sys
        from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
        from tensor_placement_optimizer.request import parse_optimization_request

        sys.path.insert(0, str(ROOT / "examples"))
        from export_real_blocks_pt2 import CASES, export_case

        with tempfile.TemporaryDirectory() as directory:
            for case in CASES:
                path = export_case(case, directory)
                session = XpuOptimizationSession.from_request(
                    parse_optimization_request({
                        "schema_version": 2,
                        "source": str(path),
                        "hardware": "A4E",
                    }),
                    source_root=ROOT / "third_party" / "xpu-simulator",
                )
                partition = session.partition()
                problem, _domains, _provider = (
                    session.build_physical_segment_problem()
                )
                self.assertEqual(len(problem.kernels), len(partition.stages))
                self.assertEqual(
                    len(problem.kernels), len(session.recommended_cuts) + 1,
                )

    def test_explicit_projection_boundary_groups_sibling_slices(self):
        import sys
        from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
        from tensor_placement_optimizer.request import parse_optimization_request

        sys.path.insert(0, str(ROOT / "examples"))
        from export_real_blocks_pt2 import CASES, export_case

        case = next(case for case in CASES if case.name == "mla_q_kv_a_projection")
        with tempfile.TemporaryDirectory() as directory:
            path = export_case(case, directory)
            session = XpuOptimizationSession.from_request(
                parse_optimization_request({
                    "schema_version": 2, "source": str(path), "hardware": "A4E",
                }),
                source_root=ROOT / "third_party" / "xpu-simulator",
            )
            default, _, _ = session.build_physical_kernel_cut_problem()
            grouped, _, _ = session.build_physical_kernel_cut_problem(
                isolated_operations=frozenset({"matmul/contract"})
            )
            self.assertEqual(len(default.kernels), 4)
            self.assertEqual(len(grouped.kernels), 2)
            self.assertEqual(grouped.kernels[0].outputs, ("matmul",))
            self.assertEqual(grouped.kernels[1].inputs, ("matmul",))

    def test_pinned_dense_ffn_intake_and_cut_discovery(self):
        from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession

        request = load_optimization_request(
            ROOT / "examples" / "xpu_dense_ffn_request.yaml"
        )
        session = XpuOptimizationSession.from_request(
            request, source_root=ROOT / "third_party" / "xpu-simulator"
        )

        summary = session.summary()
        self.assertEqual(summary["operation_count"], 5)
        self.assertEqual(summary["parameter_count"], 3)
        self.assertEqual(summary["result_values"], ("linear_2",))
        self.assertEqual(summary["recommended_cuts"], ("mul",))
        self.assertEqual(summary["input_shapes"], {"hidden": (32, 7168)})


if __name__ == "__main__":
    unittest.main()
