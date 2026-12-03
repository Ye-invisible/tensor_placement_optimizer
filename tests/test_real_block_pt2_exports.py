import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is optional")
class RealBlockPt2ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sys

        sys.path.insert(0, str(ROOT / "examples"))
        import export_real_blocks_pt2

        cls.owner = export_real_blocks_pt2

    def test_three_cases_export_and_preserve_manifested_outputs(self):
        import torch

        with tempfile.TemporaryDirectory() as directory:
            paths = self.owner.export_all(directory)
            observed = []
            for case, path in zip(self.owner.CASES, paths, strict=True):
                extra = {"placement.block.json": "", "xroof.card.json": ""}
                program = torch.export.load(path, extra_files=extra)
                manifest = json.loads(extra["placement.block.json"])
                profile = json.loads(extra["xroof.card.json"])
                outputs = program.module()(*case.inputs())
                outputs = outputs if isinstance(outputs, tuple) else (outputs,)
                observed.append(case.name)

                self.assertEqual(manifest["name"], case.name)
                self.assertEqual(manifest["derived_from"], case.source)
                self.assertEqual(
                    [tuple(output.shape) for output in outputs],
                    [shape for _name, shape in case.outputs],
                )
                self.assertEqual(
                    [item["dtype"] for item in manifest["outputs"]],
                    [str(output.dtype) for output in outputs],
                )
                self.assertEqual(profile["schema_version"], "saved-card-profiles/2")
                self.assertTrue(path.stat().st_size > 0)

        self.assertEqual(observed, [case.name for case in self.owner.CASES])


if __name__ == "__main__":
    unittest.main()
