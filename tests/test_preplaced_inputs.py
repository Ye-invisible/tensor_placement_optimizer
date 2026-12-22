import unittest

from tensor_placement_optimizer.io import parse_problem
from tensor_placement_optimizer.model import PhysicalKernelCostResult, Placement, TransitionCostEstimate
from tensor_placement_optimizer.physical_dp import (
    optimize_physical_placements,
    optimize_with_beam_incumbent,
)


DRAM = Placement('test', 'dram')
SRAM = Placement('test', 'sram')


class Domains:
    def __init__(self, capacity=2):
        self.capacity = capacity

    def placements_for(self, tensor):
        return (DRAM, SRAM)

    def validate_live_state(self, tensors, inventory):
        return sum(value == SRAM for value in inventory.values()) <= self.capacity


class Costs:
    def __init__(self):
        self.queries = []

    def evaluate_fixed_inputs(self, kernel, tensors, inventory, artifacts, selected):
        self.queries.append((kernel.id, dict(inventory), dict(selected)))
        expected = {'x': SRAM} if kernel.id == 'first' else {'x': DRAM, 'h': DRAM, 'weight': SRAM}
        if selected != expected:
            return (PhysicalKernelCostResult(False),)
        copies = sum(inventory[name] != value for name, value in selected.items())
        return (PhysicalKernelCostResult(True, 1 + 7 * copies, ((kernel.outputs[0], DRAM),)),)

    def estimate_transition(self, kernel, tensors, inventory, artifacts, selected):
        copies = sum(inventory[name] != value for name, value in selected.items())
        return TransitionCostEstimate('supported', 7 * copies)


def problem():
    return parse_problem({
        'schema_version': 1,
        'tensors': [{'id': name, 'shape': {'M': 1}, 'dtype': 'bf16'} for name in ('x', 'weight', 'h', 'out')],
        'kernels': [
            {'id': 'first', 'operation': 'test', 'inputs': ['x'], 'outputs': ['h']},
            {'id': 'second', 'operation': 'test', 'inputs': ['x', 'h', 'weight'], 'outputs': ['out']},
        ],
        'graph_inputs': ['x', 'weight'],
        'graph_outputs': ['out'],
        'initial_placements': {'x': DRAM.to_dict(), 'weight': DRAM.to_dict()},
        'required_output_placements': {'out': DRAM.to_dict()},
    })


class PreplacedTests(unittest.TestCase):
    def test_preselection_preserves_preplaced_result(self):
        result = optimize_physical_placements(
            problem(), Domains(), Costs(), initial_input_policy='preplaced',
            transition_preselection=True, mapping_baseline_pruning=True,
        )
        self.assertEqual(result.total_latency_ns, 9)

    def test_intermediate_conversion_is_charged(self):
        from dataclasses import replace

        class IntermediateCosts(Costs):
            def evaluate_fixed_inputs(self, kernel, *args):
                results = super().evaluate_fixed_inputs(kernel, *args)
                if kernel.id == 'first':
                    return tuple(
                        replace(result, output_placements=(('h', SRAM),))
                        if result.feasible else result for result in results
                    )
                return results

        result = optimize_physical_placements(
            problem(), Domains(capacity=3), IntermediateCosts(), initial_input_policy='preplaced'
        )
        self.assertEqual(result.total_latency_ns, 16)

    def test_late_input_enters_only_at_its_first_use(self):
        costs = Costs()
        result = optimize_physical_placements(problem(), Domains(), costs, initial_input_policy='preplaced')
        self.assertEqual(result.total_latency_ns, 9)
        self.assertEqual(dict(result.initial_placements), {'x': SRAM, 'weight': SRAM})
        self.assertEqual(result.decisions[0].latency_ns, 1)
        self.assertEqual(result.decisions[1].latency_ns, 8)
        self.assertTrue(all(
            'weight' not in inventory for kernel, inventory, _ in costs.queries
            if kernel == 'first'
        ))
        self.assertTrue(all(
            inventory['weight'] == selected['weight']
            for kernel, inventory, selected in costs.queries if kernel == 'second'
        ))

    def test_late_input_does_not_consume_earlier_capacity(self):
        result = optimize_physical_placements(
            problem(), Domains(capacity=1), Costs(), initial_input_policy='preplaced'
        )
        self.assertEqual(result.total_latency_ns, 9)

    def test_default_still_charges_initial_transfers(self):
        result = optimize_physical_placements(problem(), Domains(), Costs())
        self.assertEqual(result.total_latency_ns, 23)
        self.assertEqual(dict(result.initial_placements), {'x': DRAM, 'weight': DRAM})

    def test_preplaced_can_be_reproduced_with_fixed_initial_inventory(self):
        from dataclasses import replace
        selected = optimize_physical_placements(problem(), Domains(), Costs(), initial_input_policy='preplaced')
        fixed = replace(problem(), initial_placements=selected.initial_placements)
        replay = optimize_physical_placements(fixed, Domains(), Costs())
        self.assertEqual(selected.total_latency_ns, replay.total_latency_ns)

    def test_beam_incumbent_uses_preplaced_first_use_policy(self):
        search = optimize_with_beam_incumbent(
            problem(), Domains(), Costs(), baseline_beam_width=4,
            initial_input_policy='preplaced',
        )
        self.assertEqual(search.baseline.total_latency_ns, 9)
        self.assertEqual(search.result.total_latency_ns, 9)
        self.assertEqual(
            dict(search.result.initial_placements), {'x': SRAM, 'weight': SRAM}
        )


if __name__ == '__main__':
    unittest.main()
