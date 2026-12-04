import unittest
from itertools import product
from dataclasses import replace

from tensor_placement_optimizer.backends.mimic_placed_block import (
    MimicPlacedBlockCostModel, SourceInventoryEntry, SemanticPlacedBlock,
    MimicHardwareReference, open_placed_block,
)
from tensor_placement_optimizer.fixed_baseline import FixedPlacementStep, execute_fixed_placement_plan
from tensor_placement_optimizer.io import parse_problem
from tensor_placement_optimizer.model import PhysicalKernelCostResult, Placement, TransitionCostEstimate
from tensor_placement_optimizer.physical_dp import optimize_physical_placements


class Domains:
    def __init__(self, values):
        self.values = values

    def placements_for(self, tensor):
        return self.values[tensor.id]


class TransitionPreselectionTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = Placement('test','a'), Placement('test','b')
        self.problem = parse_problem({
            'schema_version':1,
            'tensors':[{'id':n,'shape':{'M':8},'dtype':'bf16'} for n in ('x','h','y')],
            'kernels':[
                {'id':'k0','operation':'mimic','inputs':['x'],'outputs':['h']},
                {'id':'k1','operation':'mimic','inputs':['h'],'outputs':['y']},
            ],
            'graph_inputs':['x'],'graph_outputs':['y'],
            'initial_placements':{'x':self.a.to_dict()},
        })
        self.values = {name:(self.a,self.b) for name in ('x','h','y')}
        self.domains = Domains(self.values)

    def test_mock_preview_is_read_only_and_bounds_every_result(self):
        session = open_placed_block(SemanticPlacedBlock(self.problem.kernels[0],self.problem.tensors_by_id),
            MimicHardwareReference(self.values,seed=42,transition_scale_ns=1000))
        source={'x':SourceInventoryEntry(self.a)}
        self.assertEqual(session.estimate_transition(source_inventory=source,requested_inputs={'x':self.a}).lower_bound_ns,0)
        bound=session.estimate_transition(source_inventory=source,requested_inputs={'x':self.b})
        self.assertGreater(bound.lower_bound_ns,0)
        self.assertEqual(session.records,[])
        self.assertEqual(source,{'x':SourceInventoryEntry(self.a)})
        results=session.evaluate(source,{'x':self.b})
        self.assertTrue(all(r.latency_ns>=bound.lower_bound_ns for r in results))

    def test_exact_matches_independent_path_enumeration_over_twenty_seeds(self):
        saved=0
        for seed in range(20):
            def model():
                return MimicPlacedBlockCostModel(self.values,seed=seed,transition_scale_ns=1000)
            baseline=optimize_physical_placements(self.problem,self.domains,model())
            layers=[]
            selected=optimize_physical_placements(self.problem,self.domains,model(),
                transition_preselection=True,upper_bound_ns=baseline.total_latency_ns,layer_statistics=layers)
            totals=[]
            for choices in product((self.a,self.b),repeat=4):
                plan=(FixedPlacementStep('k0',(('x',choices[0]),),(('h',choices[1]),)),
                      FixedPlacementStep('k1',(('h',choices[2]),),(('y',choices[3]),)))
                totals.append(execute_fixed_placement_plan(self.problem,model(),plan).total_latency_ns)
            self.assertEqual(selected.total_latency_ns,min(totals))
            self.assertEqual(selected.total_latency_ns,baseline.total_latency_ns)
            saved+=selected.stats.transition_pruned_queries
            self.assertEqual(sum(x['transition_queries'] for x in layers),selected.stats.transition_queries)
        self.assertGreater(saved,0)

    def test_identity_of_every_label_precedes_conversions_without_duplicates(self):
        events=[]
        parent=MimicPlacedBlockCostModel
        class RecordingCost(parent):
            def evaluate_fixed_inputs(self,kernel,tensors,current,artifacts,selected,**kwargs):
                events.append((kernel.id,all(current[n]==p for n,p in selected.items())))
                return super().evaluate_fixed_inputs(kernel,tensors,current,artifacts,selected,**kwargs)
        result=optimize_physical_placements(self.problem,self.domains,RecordingCost(self.values,seed=1),transition_preselection=True)
        for kernel in self.problem.kernels:
            flags=[flag for name,flag in events if name==kernel.id]
            self.assertEqual(flags,sorted(flags,reverse=True))
        self.assertEqual(result.stats.input_combinations,result.stats.identity_queries+result.stats.transition_queries)

    def test_unknown_continues_and_internal_error_propagates(self):
        class Unknown(MimicPlacedBlockCostModel):
            def estimate_transition(self,*args):
                return TransitionCostEstimate('unknown',reason='not modeled')
        actual=optimize_physical_placements(self.problem,self.domains,Unknown(self.values,seed=3),transition_preselection=True)
        expected=optimize_physical_placements(self.problem,self.domains,MimicPlacedBlockCostModel(self.values,seed=3))
        self.assertEqual(actual.total_latency_ns,expected.total_latency_ns)
        self.assertGreater(actual.stats.transition_unknown_queries,0)
        class Broken(Unknown):
            def estimate_transition(self,*args):
                raise RuntimeError('preview bug')
        with self.assertRaisesRegex(RuntimeError,'preview bug'):
            optimize_physical_placements(self.problem,self.domains,Broken(self.values),transition_preselection=True)

    def test_no_identity_path_does_not_discard_valid_conversion(self):
        owner=self
        class Cost:
            def estimate_transition(self,*args):
                return TransitionCostEstimate('supported',3)
            def evaluate_fixed_inputs(self,kernel,tensors,current,artifacts,selected):
                n=kernel.inputs[0]
                if selected[n]==current[n]:
                    return (PhysicalKernelCostResult(False),)
                return (PhysicalKernelCostResult(True,4,((kernel.outputs[0],owner.a),)),)
        result=optimize_physical_placements(self.problem,self.domains,Cost(),transition_preselection=True)
        self.assertEqual(result.total_latency_ns,8)

    def test_invalid_lower_bounds_are_rejected(self):
        for args in [('supported',-1),('supported',True),('unknown',0),('infeasible',1),('invalid',None)]:
            with self.assertRaises(ValueError):
                TransitionCostEstimate(*args)

    def test_proven_infeasible_conversion_never_calls_full_evaluate(self):
        owner=self
        class Cost:
            def estimate_transition(self,*args):
                return TransitionCostEstimate('infeasible', reason='no legal route')
            def evaluate_fixed_inputs(self,kernel,tensors,current,artifacts,selected):
                owner.assertTrue(all(current[n]==p for n,p in selected.items()))
                return (PhysicalKernelCostResult(True,1,((kernel.outputs[0],owner.a),)),)
        result=optimize_physical_placements(self.problem,self.domains,Cost(),transition_preselection=True)
        self.assertEqual(result.total_latency_ns,2)
        self.assertEqual(result.stats.transition_infeasible_queries,2)
        self.assertEqual(result.stats.cost_queries,2)

    def test_equal_bound_candidate_is_evaluated(self):
        owner=self
        class Cost:
            def estimate_transition(self,*args):
                return TransitionCostEstimate('supported',5)
            def evaluate_fixed_inputs(self,kernel,*args):
                return (PhysicalKernelCostResult(True,5,((kernel.outputs[0],owner.a),)),)
        single=replace(self.problem,kernels=self.problem.kernels[:1],graph_outputs=('h',))
        result=optimize_physical_placements(single,self.domains,Cost(),transition_preselection=True,upper_bound_ns=5)
        self.assertEqual(result.total_latency_ns,5)
        self.assertEqual(result.stats.transition_pruned_queries,0)
        self.assertEqual(result.stats.cost_queries,2)


if __name__=='__main__':
    unittest.main()
