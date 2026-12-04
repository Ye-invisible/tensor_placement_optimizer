import unittest
import pickle
from dataclasses import replace

from tensor_placement_optimizer.backends.mimic_placed_block import MimicPlacedBlockCostModel, MimicCustodyHandle
from tensor_placement_optimizer.io import parse_problem
from tensor_placement_optimizer.model import Placement
from tensor_placement_optimizer.physical_dp import optimize_physical_placements


class Domains:
    def __init__(self, values):
        self.values = values

    def placements_for(self, tensor):
        return self.values[tensor.id]


class LegacyCost:
    """Expose only the original full-frontier API for comparison."""
    def __init__(self, model):
        self.model = model

    def evaluate_fixed_inputs(self, *args):
        return self.model.evaluate_fixed_inputs(*args)

    def state_signature(self, *args):
        return self.model.state_signature(*args)


class SearchAccelerationTests(unittest.TestCase):
    def test_placement_cached_hash_preserves_value_identity(self):
        placement = Placement.from_dict({
            'backend': 'physical', 'kind': 'tensor',
            'attributes': {'mesh': {'row': 4, 'col': 4}, 'memory': 'rsram'},
        })
        cloned = Placement.from_dict(placement.to_dict())
        before = placement.to_dict()
        self.assertEqual(hash(placement), hash((placement.backend, placement.kind, placement.attributes)))
        self.assertEqual(hash(placement), hash(cloned))
        self.assertEqual({placement: 'found'}[cloned], 'found')
        self.assertEqual(placement.to_dict(), before)
        restored = pickle.loads(pickle.dumps(placement))
        self.assertNotIn('_cached_hash', restored.__dict__)
        self.assertEqual(hash(restored), hash(placement))

    def setUp(self):
        self.p0, self.p1 = Placement('test', 'p0'), Placement('test', 'p1')
        self.problem = parse_problem({
            'schema_version': 1,
            'tensors': [{'id': name, 'shape': {'M': 8}, 'dtype': 'bf16'} for name in ('x', 'h', 't', 'y')],
            'kernels': [
                {'id': 'h', 'operation': 'mimic', 'inputs': ['x'], 'outputs': ['h']},
                {'id': 't', 'operation': 'mimic', 'inputs': ['x'], 'outputs': ['t']},
                {'id': 'y', 'operation': 'mimic', 'inputs': ['h', 't'], 'outputs': ['y']},
            ],
            'graph_inputs': ['x'], 'graph_outputs': ['y'],
            'initial_placements': {'x': self.p0.to_dict()},
        })
        self.problem = replace(self.problem, required_output_placements=(('y', self.p0),))
        self.values = {t.id: (self.p0, self.p1) for t in self.problem.tensors}
        self.domains = Domains(self.values)

    def test_acceleration_preserves_exact_cost_and_reduces_queries(self):
        hits = 0
        for seed in range(20):
            original = MimicPlacedBlockCostModel(self.values, seed=seed)
            expected = optimize_physical_placements(self.problem, self.domains, LegacyCost(original))
            model = MimicPlacedBlockCostModel(self.values, seed=seed)
            actual = optimize_physical_placements(self.problem, self.domains, model)
            self.assertEqual(actual.total_latency_ns, expected.total_latency_ns)
            self.assertEqual(actual.decisions, expected.decisions)
            self.assertLessEqual(actual.stats.cost_queries, expected.stats.cost_queries)
            hits += actual.stats.cost_cache_hits
        self.assertGreater(hits, 0)

    def test_filtered_frontier_preserves_cost_custody_and_digest(self):
        model = MimicPlacedBlockCostModel(self.values, seed=42)
        kernel = self.problem.kernels[-1]
        args = (kernel, self.problem.tensors_by_id,
                {'h': self.p0, 't': self.p1}, {'h': MimicCustodyHandle('0')},
                {'h': self.p1, 't': self.p0})
        full = model.evaluate_fixed_inputs(*args)
        filtered = model.evaluate_constrained_inputs(*args, {'y': self.p0})
        self.assertEqual(filtered, tuple(r for r in full if dict(r.output_placements)['y'] == self.p0))
        key = model.query_cache_key(kernel, args[2], args[3], args[4])
        other = model.query_cache_key(kernel, args[2], {'h': MimicCustodyHandle('1')}, args[4])
        self.assertNotEqual(key, other)

    def test_output_with_later_consumer_is_not_frozen_at_production(self):
        problem = replace(self.problem, graph_outputs=('h', 'y'),
                          required_output_placements=(('h', self.p0), ('y', self.p0)))
        for seed in range(10):
            expected = optimize_physical_placements(problem, self.domains,
                LegacyCost(MimicPlacedBlockCostModel(self.values, seed=seed)))
            actual = optimize_physical_placements(problem, self.domains,
                MimicPlacedBlockCostModel(self.values, seed=seed), cost_cache_size=1)
            self.assertEqual(actual.decisions, expected.decisions)


if __name__ == '__main__':
    unittest.main()
