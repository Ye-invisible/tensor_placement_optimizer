import unittest
import pickle
from dataclasses import replace

from tensor_placement_optimizer.backends.mimic_placed_block import MimicPlacedBlockCostModel, MimicCustodyHandle
from tensor_placement_optimizer.io import parse_problem
from tensor_placement_optimizer.model import Placement
from tensor_placement_optimizer.model import PhysicalKernelCostResult
from tensor_placement_optimizer.physical_dp import (
    optimize_physical_placements,
    optimize_with_beam_incumbent,
)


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
    def test_projected_rejections_keep_side_tensor_costs_separate(self):
        from tensor_placement_optimizer.backends.archlab.adapter import ArchlabPlacedBlockProvider
        p0, p1 = self.p0, self.p1

        class Cost:
            reusable_input_rejection = staticmethod(ArchlabPlacedBlockProvider.reusable_input_rejection)

            def evaluate_fixed_inputs(self, kernel, tensors, inventory, artifacts, selected):
                if kernel.id == 'h':
                    return tuple(PhysicalKernelCostResult(True, i+1, (('h', p),))
                                 for i, p in enumerate((p0, p1)))
                if kernel.id == 't':
                    if selected['x'] == p1:
                        return (PhysicalKernelCostResult(False, diagnostics=(
                            "matrix inputs require the same declared member mesh",)),)
                    if inventory['h'] == p0:
                        return (PhysicalKernelCostResult(False, diagnostics=("capacity",)),)
                return (PhysicalKernelCostResult(True, 1, ((kernel.id, p0),)),)

        baseline = optimize_physical_placements(self.problem, self.domains, Cost())
        layers = []
        cached = optimize_physical_placements(self.problem, self.domains, Cost(),
                                              cost_cache_size=16, layer_statistics=layers)
        self.assertEqual(baseline.decisions, cached.decisions)
        self.assertEqual(layers[1]['projected_cache_hits'], 2)
        self.assertEqual(baseline.stats.cost_queries, cached.stats.cost_queries+2)

    def test_layer_statistics_and_uncached_default_preserve_full_path(self):
        model = MimicPlacedBlockCostModel(self.values, seed=42)
        layers = []
        result = optimize_physical_placements(
            self.problem, self.domains, model, layer_statistics=layers
        )
        cached = optimize_physical_placements(
            self.problem, self.domains, MimicPlacedBlockCostModel(self.values, seed=42),
            cost_cache_size=1024,
        )
        self.assertEqual(result.decisions, cached.decisions)
        self.assertEqual([d.kernel_id for d in result.decisions], ['h', 't', 'y'])
        self.assertEqual(sum(d.latency_ns for d in result.decisions), result.total_latency_ns)
        self.assertEqual(result.stats.cost_cache_hits, 0)
        self.assertEqual(len(layers), 3)
        self.assertEqual(layers[1]['live_after'], ['h', 't'])
        self.assertEqual(layers[-1]['live_after'], ['y'])
        self.assertEqual(sum(row['cost_queries'] for row in layers), result.stats.cost_queries)
        self.assertEqual(sum(row['merged'] for row in layers), result.stats.merged_states)
        for row in layers:
            self.assertTrue(row['completed'])
            self.assertGreaterEqual(row['elapsed_seconds'], row['evaluation_seconds'])

    def test_partial_layer_statistics_survive_backend_timeout(self):
        class InterruptedCost:
            def evaluate_fixed_inputs(self, *args):
                raise TimeoutError('interrupted evaluation')

        layers = []
        with self.assertRaises(TimeoutError):
            optimize_physical_placements(
                self.problem, self.domains, InterruptedCost(), layer_statistics=layers
            )
        self.assertEqual(len(layers), 1)
        self.assertFalse(layers[0]['completed'])
        self.assertEqual(layers[0]['cost_queries'], 1)
        self.assertEqual(layers[0]['returned_candidates'], 0)
        self.assertEqual(layers[0]['retained_states'], 0)

    def test_upper_bound_rejects_candidate_before_artifact_update(self):
        problem = replace(self.problem, kernels=self.problem.kernels[:1],
                          graph_outputs=('h',), required_output_placements=())
        owner = self

        class Cost:
            def evaluate_fixed_inputs(self, *args):
                return (
                    PhysicalKernelCostResult(True, 100, (('h', owner.p1),), (('h', 'expensive'),)),
                    PhysicalKernelCostResult(True, 5, (('h', owner.p0),), (('h', 'cheap'),)),
                )

            def update_artifacts(self, **kwargs):
                owner.assertEqual(kwargs['result_artifacts'], {'h': 'cheap'})
                return {}

        layers = []
        result = optimize_physical_placements(
            problem, self.domains, Cost(), upper_bound_ns=5, layer_statistics=layers
        )
        self.assertEqual(result.total_latency_ns, 5)
        self.assertEqual(result.stats.bound_pruned_labels, 2)
        self.assertEqual(layers[0]['bound_pruned'], 2)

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
            actual = optimize_physical_placements(
                self.problem, self.domains, model, cost_cache_size=1024
            )
            self.assertEqual(actual.total_latency_ns, expected.total_latency_ns)
            self.assertEqual(actual.decisions, expected.decisions)
            self.assertLessEqual(actual.stats.cost_queries, expected.stats.cost_queries)
            hits += actual.stats.cost_cache_hits
        self.assertGreater(hits, 0)

    def test_combined_default_and_fallback(self):
        from argparse import ArgumentParser
        from unittest.mock import patch
        from types import SimpleNamespace
        from tensor_placement_optimizer.baseline_cli import add_baseline_options, resolve_baseline
        from tensor_placement_optimizer.physical_dp import NoFeasiblePath
        parser = ArgumentParser()
        parser.add_argument("--beam-width", type=int)
        add_baseline_options(parser)
        self.assertEqual(resolve_baseline(parser, parser.parse_args([])), ("combined", 4))
        for a, b in [(8,4),(4,8),(None,4),(8,None),(None,None)]:
            def plan(value):
                return NoFeasiblePath() if value is None else SimpleNamespace(total_latency_ns=value)
            with patch("tensor_placement_optimizer.physical_dp.optimize_physical_placements",
                       side_effect=[plan(a),plan(b),plan(1)]) as run:
                search = optimize_with_beam_incumbent(self.problem, self.domains, None)
            full, beam, main = [call.kwargs for call in run.call_args_list]
            self.assertTrue(full["inherit_only"])
            self.assertEqual(beam["max_labels_per_stage"],4)
            self.assertIsNone(main.get("max_labels_per_stage"))
            self.assertEqual(main["upper_bound_ns"],min((x for x in (a,b) if x is not None),default=None))
            self.assertEqual(search.baseline_costs,{"full-inherit":a,"beam-4":b})
            self.assertIs(full["query_cache"],main["query_cache"])
            self.assertIs(beam["query_cache"],main["query_cache"])

    def test_baseline_strategies_bound_only_the_second_pass(self):
        from argparse import ArgumentParser
        from tensor_placement_optimizer.baseline_cli import add_baseline_options, resolve_baseline

        parser = ArgumentParser()
        parser.add_argument("--beam-width", type=int)
        add_baseline_options(parser)

        def model():
            return MimicPlacedBlockCostModel(self.values, seed=42)

        exact = optimize_physical_placements(self.problem, self.domains, model())
        for name, width in (("full-inherit", None), ("beam-1", 1), ("beam-4", 4)):
            with self.subTest(name=name):
                args = parser.parse_args(["--baseline", name])
                self.assertEqual(resolve_baseline(parser, args), (name, width))
                expected = optimize_physical_placements(
                    self.problem, self.domains, model(),
                    inherit_only=name == "full-inherit", max_labels_per_stage=width,
                    cost_cache_size=4096,
                )
                search = optimize_with_beam_incumbent(
                    self.problem, self.domains, model(), baseline_beam_width=width,
                )
                self.assertEqual(search.baseline.decisions, expected.decisions)
                self.assertEqual(search.baseline.stats.cost_queries, expected.stats.cost_queries)
                self.assertEqual(search.result.total_latency_ns, exact.total_latency_ns)

    def test_beam_incumbent_reuses_queries_for_exact_search(self):
        expected = optimize_physical_placements(
            self.problem, self.domains,
            MimicPlacedBlockCostModel(self.values, seed=42),
        )
        search = optimize_with_beam_incumbent(
            self.problem,
            self.domains,
            MimicPlacedBlockCostModel(self.values, seed=42),
            baseline_beam_width=4,
            cost_cache_size=1024,
        )

        self.assertEqual(search.result.total_latency_ns, expected.total_latency_ns)
        self.assertGreater(search.baseline.total_latency_ns, 0)
        self.assertGreater(search.cache_entries, 0)
        self.assertGreater(search.result.stats.cost_cache_hits, 0)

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
