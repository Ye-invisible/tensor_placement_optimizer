from pathlib import Path
import importlib.util
import tempfile
import unittest


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH_AVAILABLE, "Torch is optional")
class TileLangProjectionNormProjectionTests(unittest.TestCase):
    def test_export_round_trip_preserves_two_outputs(self):
        import torch
        from examples.tilelang_projection_norm_projection import (
            ProjectionNormProjection,
            example_inputs,
            export_pt2,
        )

        inputs = example_inputs()
        expected = ProjectionNormProjection().eval()(*inputs)
        with tempfile.TemporaryDirectory() as directory:
            path = export_pt2(Path(directory) / "block.pt2")
            actual = torch.export.load(path).module()(*inputs)

        self.assertEqual(len(actual), 2)
        for actual_value, expected_value in zip(actual, expected):
            torch.testing.assert_close(actual_value, expected_value)


if __name__ == "__main__":
    unittest.main()
