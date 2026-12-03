import importlib.util
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is optional")
class AllCorePointwiseChainTests(unittest.TestCase):
    def test_export_round_trip(self):
        import torch
        from examples.export_allcore_pointwise_chain import (
            AllCorePointwiseChain, example_inputs, export_pt2,
        )

        inputs = example_inputs()
        expected = AllCorePointwiseChain().eval()(*inputs)
        with tempfile.TemporaryDirectory() as directory:
            path = export_pt2(Path(directory) / "chain.pt2")
            actual = torch.export.load(path).module()(*inputs)

        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
