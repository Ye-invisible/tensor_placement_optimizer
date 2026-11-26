from pathlib import Path
import importlib.util
import tempfile
import unittest


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH_AVAILABLE, "Torch is optional")
class PytorchPlacementBlockTests(unittest.TestCase):
    def test_all_blocks_execute_and_export(self):
        import torch

        from examples.pytorch_placement_blocks import (
            BLOCK_CASES,
            example_inputs,
            export_block,
            make_block,
        )

        value, = example_inputs()
        with tempfile.TemporaryDirectory() as directory:
            for case in BLOCK_CASES:
                with self.subTest(case=case.name):
                    eager = make_block(case.name)(value)
                    outputs = eager if isinstance(eager, tuple) else (eager,)
                    self.assertTrue(outputs)
                    self.assertTrue(all(item.dtype == torch.bfloat16 for item in outputs))
                    self.assertTrue(all(item.shape[0] == value.shape[0] for item in outputs))

                    path = export_block(case.name, Path(directory) / f"{case.name}.pt2")
                    loaded = torch.export.load(path).module()
                    actual = loaded(value)
                    actual_outputs = actual if isinstance(actual, tuple) else (actual,)
                    self.assertEqual([item.shape for item in actual_outputs],
                                     [item.shape for item in outputs])
                    for actual_item, expected_item in zip(actual_outputs, outputs):
                        torch.testing.assert_close(actual_item, expected_item)

    def test_initialization_is_reproducible(self):
        from examples.pytorch_placement_blocks import BLOCK_CASES, make_block

        for case in BLOCK_CASES:
            first = make_block(case.name).state_dict()
            second = make_block(case.name).state_dict()
            self.assertEqual(first.keys(), second.keys())
            for name in first:
                self.assertTrue(first[name].equal(second[name]))


if __name__ == "__main__":
    unittest.main()
