from pathlib import Path
import importlib.util
import json
import tempfile
import unittest

from tensor_placement_optimizer import load_optimization_request


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is optional")
class XpuTorchSessionTests(unittest.TestCase):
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

        partition = session.partition()
        self.assertEqual(len(partition.stages), 2)
        self.assertEqual(
            tuple(op.id for op in partition.stages[0].program.operations),
            ("linear/contract", "silu/map", "linear_1/contract", "mul/map"),
        )
        self.assertEqual(
            tuple(op.id for op in partition.stages[1].program.operations),
            ("linear_2/contract",),
        )
        self.assertIn("mul", partition.stages[0].program.result_values)
        self.assertIn("mul", {
            view.tensor_id for view in partition.stages[1].program.root_values
        })
        self.assertEqual(len(partition.links), 1)
        self.assertEqual(partition.links[0].values[0].source_tensor_id, "mul")

    def test_tiny_pt2_two_segment_placement_dp(self):
        import torch
        from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
        from tensor_placement_optimizer.request import parse_optimization_request

        class TinyDenseFfn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = torch.nn.Linear(
                    32, 64, bias=False, dtype=torch.bfloat16
                )
                self.up = torch.nn.Linear(
                    32, 64, bias=False, dtype=torch.bfloat16
                )
                self.down = torch.nn.Linear(
                    64, 32, bias=False, dtype=torch.bfloat16
                )

            def forward(self, hidden):
                return self.down(
                    torch.nn.functional.silu(self.gate(hidden)) * self.up(hidden)
                )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny_dense_ffn.pt2"
            graph = torch.export.export(
                TinyDenseFfn().eval(),
                (torch.ones(32, 32, dtype=torch.bfloat16),),
            )
            profile = {
                "schema_version": "saved-card-profiles/2",
                "scope": "card_local",
                "input_axes": {"hidden": [
                    {"label": "batch", "role": "batch"},
                    {"label": "feature", "role": "feature"},
                ]},
                "profiles": [{
                    "id": "default",
                    "default_input_shapes": {"hidden": [32, 32]},
                    "options": {
                        "mapping_mode": "core0",
                        "entry_source_memory": "dram",
                        "output_memory": "dram",
                    },
                }],
            }
            torch.export.save(
                graph, path,
                extra_files={"xroof.card.json": json.dumps(profile)},
            )
            request = parse_optimization_request({
                "schema_version": 2,
                "source": str(path),
                "hardware": "A4E",
            })
            session = XpuOptimizationSession.from_request(
                request, source_root=ROOT / "third_party" / "xpu-simulator"
            )
            selection = session.optimize()
            coverage = session.mapping_coverage()
            result = selection.segmented_result
            kernel_problem, kernel_cost_model = session.build_kernel_cut_problem()
            physical_problem, physical_domains, physical_cost = (
                session.build_physical_kernel_cut_problem()
            )
            output_id = kernel_problem.kernels[0].outputs[0]
            placements = kernel_cost_model.search_space.placements_for(
                kernel_problem.tensors_by_id[output_id]
            )

        self.assertEqual(session.recommended_cuts, ("mul",))
        self.assertEqual(kernel_cost_model.search_space.identity, "xpu-axis-bindings/1")
        self.assertEqual(len(placements), 3)
        self.assertFalse(hasattr(kernel_cost_model, "mapping_candidates"))
        self.assertEqual(
            physical_problem.kernels,
            kernel_problem.kernels,
        )
        self.assertTrue(physical_cost.identity.endswith("physical-regions/1"))
        self.assertTrue(all(
            placement in physical_domains.placements_for(
                physical_problem.tensors_by_id[tensor_id]
            )
            for tensor_id, placement in physical_problem.initial_placements
        ))
        self.assertEqual(result.total_latency_ns, 481)
        self.assertEqual(len(result.decisions), 2)
        self.assertEqual(
            [decision.latency_ns for decision in result.decisions], [314, 167]
        )
        self.assertEqual(selection.selected_kind, "whole_program")
        self.assertEqual(selection.selected_plan_id, "batch-shard")
        self.assertEqual(selection.total_latency_ns, 459)
        self.assertEqual(selection.kernel_cut_result.total_latency_ns, 695)
        self.assertEqual(
            [decision.latency_ns for decision in selection.kernel_cut_result.decisions],
            [261, 3, 261, 3, 167],
        )
        self.assertEqual(
            {candidate.plan_id: candidate.latency_ns
             for candidate in selection.whole_program_candidates},
            {"core0": 983, "batch-shard": 459, "query-shard": 459},
        )

    def test_linear_chain_mapping_contract_baseline(self):
        import torch
        from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
        from tensor_placement_optimizer.request import parse_optimization_request

        class LinearChain(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.up = torch.nn.Linear(
                    32, 64, bias=False, dtype=torch.bfloat16
                )
                self.down = torch.nn.Linear(
                    64, 32, bias=False, dtype=torch.bfloat16
                )

            def forward(self, value):
                return self.down(torch.nn.functional.silu(self.up(value)))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "linear_chain.pt2"
            graph = torch.export.export(
                LinearChain().eval(),
                (torch.ones(32, 32, dtype=torch.bfloat16),),
            )
            profile = {
                "schema_version": "saved-card-profiles/2",
                "scope": "card_local",
                "profiles": [{
                    "id": "default",
                    "default_input_shapes": {"value": [32, 32]},
                    "options": {
                        "mapping_mode": "core0",
                        "entry_source_memory": "dram",
                        "output_memory": "dram",
                    },
                }],
            }
            torch.export.save(
                graph, path,
                extra_files={"xroof.card.json": json.dumps(profile)},
            )
            request = parse_optimization_request({
                "schema_version": 2,
                "source": str(path),
                "hardware": "A4E",
            })
            session = XpuOptimizationSession.from_request(
                request, source_root=ROOT / "third_party" / "xpu-simulator"
            )
            selection = session.optimize()
            coverage = session.mapping_coverage()

        self.assertEqual(session.recommended_cuts, ("silu",))
        self.assertEqual(selection.selected_kind, "whole_program")
        self.assertEqual(selection.total_latency_ns, 409)
        self.assertEqual(selection.segmented_result.total_latency_ns, 431)
        self.assertEqual(selection.kernel_cut_result.total_latency_ns, 431)
        self.assertEqual(
            [decision.latency_ns for decision in selection.kernel_cut_result.decisions],
            [261, 3, 167],
        )
        self.assertEqual(
            [row["kernel_id"] for row in coverage],
            ["kernel_0", "kernel_1", "kernel_2"],
        )
        self.assertTrue(all(
            row["search_space"] == "xpu-axis-bindings/1"
            and row["physical_axes"] == ["core"]
            for row in coverage
        ))


if __name__ == "__main__":
    unittest.main()
