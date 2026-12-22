from pathlib import Path
import unittest

from tensor_placement_optimizer.request import parse_optimization_request


def _request():
    return {
        "schema_version": 2,
        "source": "dense_ffn.pt2",
        "hardware": "A4E",
    }


class OptimizationRequestTests(unittest.TestCase):
    def test_output_policy(self):
        document = _request()
        self.assertEqual(parse_optimization_request(document).output_policy, "gather")
        document["output_policy"] = "retain"
        self.assertEqual(parse_optimization_request(document).output_policy, "retain")
        document["output_policy"] = "unknown"
        with self.assertRaisesRegex(ValueError, "output_policy"):
            parse_optimization_request(document)

    def test_initial_input_policy(self):
        document = _request()
        self.assertEqual(parse_optimization_request(document).initial_input_policy, "dram")
        document["initial_input_policy"] = "preplaced"
        self.assertEqual(parse_optimization_request(document).initial_input_policy, "preplaced")
        document["initial_input_policy"] = "free"
        with self.assertRaisesRegex(ValueError, "initial_input_policy"):
            parse_optimization_request(document)

    def test_transition_alpha_defaults_and_validates(self):
        document = _request()
        self.assertEqual(parse_optimization_request(document).search.transition_alpha, 1.0)
        document["advanced"] = {"transition_alpha": 0.6}
        self.assertEqual(parse_optimization_request(document).search.transition_alpha, 0.6)
        document["advanced"] = {"transition_alpha": 1.1}
        with self.assertRaisesRegex(ValueError, "transition_alpha"):
            parse_optimization_request(document)

    def test_parses_torch_source_without_importing_torch(self):
        request = parse_optimization_request(
            _request(), base_dir=Path("/tmp/request")
        )

        self.assertEqual(request.workload.model_id, "dense_ffn")
        self.assertEqual(request.workload.input_shapes, ())
        self.assertEqual(request.workload.path, Path("/tmp/request/dense_ffn.pt2"))
        self.assertEqual(request.search.mode, "exact")

    def test_user_cannot_supply_a_placement_catalog(self):
        document = _request()
        document["placement_space"] = {"physical_axes": ["row", "col"]}

        with self.assertRaisesRegex(ValueError, "unknown fields"):
            parse_optimization_request(document)

    def test_dynamic_scenario_and_raw_shapes_are_optional(self):
        document = _request()
        document["scenario"] = {"batch": 32, "query": 1, "kv": 8192}
        document["advanced"] = {
            "input_shapes": {"hidden": [32, 7168]},
        }

        request = parse_optimization_request(document)

        self.assertEqual(request.workload.input_shapes, (("hidden", (32, 7168)),))
        self.assertTrue(request.scenario)

    def test_cut_overrides_are_optional_constraints(self):
        document = _request()
        document["advanced"] = {
            "force_cuts": ["mul"],
            "forbid_cuts": ["linear"],
        }

        request = parse_optimization_request(document)

        self.assertEqual(request.overrides.force_cuts, ("mul",))
        self.assertEqual(request.overrides.forbid_cuts, ("linear",))

    def test_conflicting_cut_override_fails(self):
        document = _request()
        document["advanced"] = {
            "force_cuts": ["mul"],
            "forbid_cuts": ["mul"],
        }

        with self.assertRaisesRegex(ValueError, "both forced and forbidden"):
            parse_optimization_request(document)


if __name__ == "__main__":
    unittest.main()
