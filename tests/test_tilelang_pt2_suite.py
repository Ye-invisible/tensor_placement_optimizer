import importlib.util
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT.parent / "projects" / "tilelang-samples"


@unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is optional")
@unittest.skipUnless(SAMPLES.is_dir(), "tilelang-samples checkout is unavailable")
class TileLangPt2SuiteTests(unittest.TestCase):
    def test_exports_four_audited_cases_with_source_identity(self):
        import sys

        sys.path.insert(0, str(ROOT / "scripts"))
        from export_tilelang_pt2_suite import export_suite

        with tempfile.TemporaryDirectory() as directory:
            manifest = export_suite(SAMPLES, Path(directory))

        self.assertEqual(manifest["case_count"], 4)
        self.assertEqual(
            [case["id"] for case in manifest["cases"]],
            [
                "minimax_dense_ffn",
                "residual_add_rmsnorm",
                "mla_q_kv_a_projection",
                "projection_norm_projection",
            ],
        )
        self.assertTrue(all(
            len(case["source_sha256"]) == 64
            and len(case["pt2_sha256"]) == 64
            for case in manifest["cases"]
        ))
        self.assertEqual(
            manifest["cases"][-1]["gem5_status"],
            "existing_baseline_51038_cycles",
        )
        self.assertEqual(
            manifest["cases"][0]["outputs"][0]["dtype"],
            "torch.float32",
        )


if __name__ == "__main__":
    unittest.main()
