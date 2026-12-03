import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class MimicEvidenceTests(unittest.TestCase):
    def test_report_matches_oracle_and_preserves_bounded_optimum(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "mimic-evidence.json"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "run_mimic_evidence.py"),
                    "--seeds", "3",
                    "--output", str(output),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["correctness"]["matched"], 3)
        self.assertEqual(report["search"]["upper_bound"]["same_optimum"], 3)
        self.assertEqual(set(report["search"]["summary"]), {"1", "2", "4"})


if __name__ == "__main__":
    unittest.main()
