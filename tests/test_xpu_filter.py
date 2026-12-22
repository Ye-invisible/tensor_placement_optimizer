from types import SimpleNamespace as Obj
from unittest import TestCase

from tensor_placement_optimizer.backends.xpu.placed_block import distributed_rejection


def op(kind="map", reindex=None, dtype="bf16"):
    return Obj(id="op", kind=Obj(value=kind), tensor_reindex=reindex,
               value_slice=None, tensor_views=(Obj(dtype="bf16"), Obj(dtype=dtype)))


class FilterTests(TestCase):
    def test_unsupported(self):
        self.assertIn("reindex", distributed_rejection([op(reindex=True)]))
        self.assertIn("dtype", distributed_rejection([op(dtype="fp32")]))
        self.assertIn("single", distributed_rejection([op("contraction"), op()]))

    def test_defer(self):
        self.assertIsNone(distributed_rejection([op(), op()]))
        self.assertIsNone(distributed_rejection([op("contraction", dtype="fp32")]))
