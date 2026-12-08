import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from tensor_placement_optimizer.backends.xpu.placed_block import XpuPlacedBlockProvider
from tensor_placement_optimizer.model import KernelSpec, Placement, freeze


class XpuTransitionEstimateTests(unittest.TestCase):
    def setUp(self):
        self.provider = object.__new__(XpuPlacedBlockProvider)
        self.session = SimpleNamespace(input_views={'x': object()})
        self.provider._session = Mock(return_value=self.session)
        self.provider._encode = Mock(side_effect=lambda p: SimpleNamespace(xpu=p))
        self.inventory = {'x': Placement('test', 'dram'), 'residual': Placement('test', 'rsram')}
        self.artifacts = {'residual': object()}
        self.source = {'x': object(), 'residual': object()}
        self.provider._source_inventory = Mock(return_value=self.source)
        self.kernel = KernelSpec('k', 'test', ('x',), ('y',), freeze({'segment_index': 0}))

    def call(self):
        return self.provider.estimate_transition(
            self.kernel, {}, self.inventory, self.artifacts, {'x': self.inventory['x']}
        )

    def test_floor_and_complete_inventory_are_preserved(self):
        self.session.estimate_transition = Mock(return_value=SimpleNamespace(
            status='supported', lower_bound_ns=12.9, reason='mandatory memory service'))
        result = self.call()
        self.assertEqual(result.lower_bound_ns, 12)
        self.provider._source_inventory.assert_called_once_with(
            self.session, {}, self.inventory, self.artifacts, {'x': self.inventory['x']}
        )
        self.assertIs(self.session.estimate_transition.call_args.kwargs['source_inventory'], self.source)

    def test_old_version_and_unknown_remain_unknown(self):
        self.assertEqual(self.call().status, 'unknown')
        self.session.estimate_transition = Mock(return_value=SimpleNamespace(
            status='unknown', lower_bound_ns=None, reason='reshard unsupported'))
        self.assertIsNone(self.call().lower_bound_ns)

    def test_identity_and_infeasible(self):
        self.session.estimate_transition = Mock(return_value=SimpleNamespace(
            status='supported', lower_bound_ns=0.0, reason='identity'))
        self.assertEqual(self.call().lower_bound_ns, 0)
        self.session.estimate_transition.return_value = SimpleNamespace(
            status='infeasible', lower_bound_ns=None, reason='inventory exceeds capacity')
        self.assertEqual(self.call().status, 'infeasible')

    def test_bad_bound_and_internal_error_propagate(self):
        self.session.estimate_transition = Mock()
        for value in (-1, float('nan'), float('inf'), True):
            self.session.estimate_transition.return_value = SimpleNamespace(
                status='supported', lower_bound_ns=value, reason='bad')
            with self.assertRaises(ValueError):
                self.call()
        self.session.estimate_transition.side_effect = RuntimeError('backend bug')
        with self.assertRaisesRegex(RuntimeError, 'backend bug'):
            self.call()


if __name__ == '__main__':
    unittest.main()
