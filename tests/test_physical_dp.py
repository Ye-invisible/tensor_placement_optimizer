import unittest
from itertools import product

from tensor_placement_optimizer.fixed_baseline import (
    FixedPlacementStep, execute_fixed_placement_plan,
)
from tensor_placement_optimizer.io import parse_problem
from tensor_placement_optimizer.model import (
    PhysicalKernelCostResult, Placement, TransitionCostEstimate,
)
from tensor_placement_optimizer.physical_dp import optimize_physical_placements
from tensor_placement_optimizer.physical_domain import (
    EnumeratedPhysicalPlacementDomainProvider, row_col_reference_domain,
)


def _placement(name):
    return Placement("physical-test", name)


class _StaticDomains:
    def __init__(self, values):
        self.values = values

    def placements_for(self, tensor):
        return self.values.get(tensor.id, ())


class PhysicalDpTests(unittest.TestCase):
    def test_unknown_transition_with_upper_bound_skips_mapping_lower_bound_prune(self):
        p0, p1 = _placement("p0"), _placement("p1")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "out", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [{"id": "k", "operation": "k",
                         "inputs": ["x"], "outputs": ["out"]}],
            "graph_inputs": ["x"], "graph_outputs": ["out"],
            "initial_placements": {"x": p0.to_dict()},
        })
        owner = self

        class Cost:
            def estimate_transition(self, kernel, tensors, inventory, artifacts, selected):
                return (TransitionCostEstimate("supported", 0)
                        if selected["x"] == p0
                        else TransitionCostEstimate("unknown"))

            def evaluate_fixed_inputs(self, kernel, tensors, inventory, artifacts, selected):
                return (PhysicalKernelCostResult(True, 1, (("out", p0),)),)

        result = optimize_physical_placements(
            problem,
            _StaticDomains({"x": (p0, p1), "out": (p0,)}),
            Cost(),
            upper_bound_ns=5,
            transition_preselection=True,
            mapping_baseline_pruning=True,
        )

        self.assertEqual(result.total_latency_ns, 1)
        self.assertEqual(result.stats.transition_unknown_queries, 1)

    def test_upper_bound_prunes_only_strictly_more_expensive_labels(self):
        p0, p1 = _placement("p0"), _placement("p1")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "out", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [{"id": "k", "operation": "k",
                         "inputs": ["x"], "outputs": ["out"]}],
            "graph_inputs": ["x"],
            "graph_outputs": ["out"],
            "initial_placements": {"x": p0.to_dict()},
        })

        class Cost:
            def evaluate_fixed_inputs(self, *args):
                return (
                    PhysicalKernelCostResult(True, 5, (("out", p0),)),
                    PhysicalKernelCostResult(True, 10, (("out", p1),)),
                )

        result = optimize_physical_placements(
            problem,
            _StaticDomains({"x": (p0,), "out": (p0, p1)}),
            Cost(),
            upper_bound_ns=5,
        )

        self.assertEqual(result.total_latency_ns, 5)
        self.assertEqual(result.stats.bound_pruned_labels, 1)

    def test_memory_preflight_skips_full_backend_evaluation(self):
        p0, p1 = _placement("p0"), _placement("p1")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": name, "shape": {"M": 1}, "dtype": "bf16"}
                for name in ("x", "out")
            ],
            "kernels": [{"id": "k", "operation": "k", "inputs": ["x"], "outputs": ["out"]}],
            "graph_inputs": ["x"], "graph_outputs": ["out"],
            "initial_placements": {"x": p0.to_dict()},
        })
        evaluated = []

        class Cost:
            def preflight_transition(self, kernel, tensors, current, artifacts, selected):
                return "transient RSRAM capacity" if selected["x"] == p1 else None

            def evaluate_fixed_inputs(self, kernel, tensors, current, artifacts, selected):
                evaluated.append(selected["x"])
                return (PhysicalKernelCostResult(True, 1, (("out", p0),)),)

        result = optimize_physical_placements(
            problem, _StaticDomains({"x": (p0, p1), "out": (p0,)}), Cost()
        )

        self.assertEqual(result.total_latency_ns, 1)
        self.assertEqual(evaluated, [p0])
        self.assertEqual(result.stats.memory_preflight_pruned_queries, 1)

    def test_backend_supported_domain_is_filtered_before_enumeration(self):
        p0, p1 = _placement("p0"), _placement("p1")
        owner = self
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": name, "shape": {"M": 1}, "dtype": "bf16"}
                for name in ("x", "out")
            ],
            "kernels": [{"id": "k", "operation": "k", "inputs": ["x"], "outputs": ["out"]}],
            "graph_inputs": ["x"], "graph_outputs": ["out"],
            "initial_placements": {"x": p0.to_dict()},
        })

        class Cost:
            def supported_placements_for(self, tensor, placements):
                return tuple(placement for placement in placements if placement == p0)

            def evaluate_fixed_inputs(self, kernel, tensors, current, artifacts, selected):
                owner.assertEqual(selected["x"], p0)
                return (PhysicalKernelCostResult(True, 1, (("out", p0),)),)

        result = optimize_physical_placements(
            problem, _StaticDomains({"x": (p0, p1), "out": (p0, p1)}), Cost()
        )

        self.assertEqual(result.stats.domain_pruned_placements, 2)

    def test_frozen_required_output_is_pruned_before_next_kernel(self):
        p0, p1 = _placement("p0"), _placement("p1")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": name, "shape": {"M": 1}, "dtype": "bf16"}
                for name in ("x", "z", "y", "out")
            ],
            "kernels": [
                {"id": "produce_y", "operation": "produce",
                 "inputs": ["x"], "outputs": ["y"]},
                {"id": "produce_out", "operation": "produce",
                 "inputs": ["z"], "outputs": ["out"]},
            ],
            "graph_inputs": ["x", "z"],
            "graph_outputs": ["y", "out"],
            "initial_placements": {"x": p0.to_dict(), "z": p0.to_dict()},
            "required_output_placements": {"y": p0.to_dict()},
        })
        second_queries = []

        class Cost:
            def evaluate_fixed_inputs(
                self, kernel, tensors, inventory, artifacts, selected,
            ):
                if kernel.id == "produce_y":
                    return (
                        PhysicalKernelCostResult(True, 10, (("y", p0),)),
                        PhysicalKernelCostResult(True, 1, (("y", p1),)),
                    )
                second_queries.append(dict(inventory))
                return (PhysicalKernelCostResult(True, 1, (("out", p0),)),)

        result = optimize_physical_placements(
            problem,
            _StaticDomains({
                "x": (p0,), "z": (p0,), "y": (p0, p1), "out": (p0,),
            }),
            Cost(),
        )

        self.assertEqual(result.total_latency_ns, 11)
        self.assertEqual(len(second_queries), 1)
        self.assertEqual(second_queries[0]["y"], p0)
        self.assertEqual(result.stats.constraint_pruned_labels, 1)

    def test_dp_matches_exhaustive_fixed_plan_oracle(self):
        p0, p1 = _placement("p0"), _placement("p1")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "bias", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "h", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "y", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [
                {"id": "produce", "operation": "produce", "inputs": ["x"],
                 "outputs": ["h"]},
                {"id": "join", "operation": "join", "inputs": ["h", "bias"],
                 "outputs": ["y"]},
            ],
            "graph_inputs": ["x", "bias"],
            "graph_outputs": ["y"],
            "initial_placements": {"x": p0.to_dict(), "bias": p1.to_dict()},
            "required_output_placements": {"y": p0.to_dict()},
        })

        class Cost:
            def evaluate_fixed_inputs(
                self, kernel, tensors, inventory, artifacts, selected,
            ):
                outputs = (p0, p1) if kernel.id == "produce" else (p0,)
                transition = sum(
                    3 for name, target in selected.items()
                    if inventory[name] != target
                )
                compute = (
                    8 if kernel.id == "produce" and selected["x"] == p0 else
                    2 if kernel.id == "produce" else
                    20 if selected["h"] == p0 else 1
                )
                return tuple(
                    PhysicalKernelCostResult(
                        True,
                        transition + compute + (1 if output == p1 else 0),
                        ((kernel.outputs[0], output),),
                        retained_input_placements=tuple(sorted(selected.items())),
                    )
                    for output in outputs
                )

        domains = _StaticDomains({
            name: (p0, p1) for name in ("x", "bias", "h", "y")
        })
        dp = optimize_physical_placements(problem, domains, Cost())

        fixed_costs = []
        # Every complete placement plan is evaluated independently. There is
        # no DP state merge or pruning in this oracle.
        for x_target, h_output, h_target, bias_target in product(
            (p0, p1), repeat=4
        ):
            plan = (
                FixedPlacementStep(
                    "produce", (("x", x_target),), (("h", h_output),)
                ),
                FixedPlacementStep(
                    "join",
                    (("h", h_target), ("bias", bias_target)),
                    (("y", p0),),
                ),
            )
            fixed_costs.append(execute_fixed_placement_plan(
                problem, Cost(), plan
            ).total_latency_ns)

        self.assertEqual(len(fixed_costs), 16)
        self.assertEqual(dp.total_latency_ns, min(fixed_costs))
        self.assertEqual(dp.total_latency_ns, 7)

    def test_label_budget_prunes_after_each_kernel(self):
        p0, p1 = _placement("p0"), _placement("p1")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "out", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [{"id": "produce", "operation": "produce",
                         "inputs": ["x"], "outputs": ["out"]}],
            "graph_inputs": ["x"],
            "graph_outputs": ["out"],
            "initial_placements": {"x": p0.to_dict()},
        })

        class Cost:
            def evaluate_fixed_inputs(
                self, kernel, tensors, inventory, artifacts, selected,
            ):
                return (
                    PhysicalKernelCostResult(True, 2, (("out", p0),)),
                    PhysicalKernelCostResult(True, 1, (("out", p1),)),
                )

        result = optimize_physical_placements(
            problem,
            _StaticDomains({"x": (p0,), "out": (p0, p1)}),
            Cost(),
            max_labels_per_stage=1,
        )

        self.assertEqual(result.total_latency_ns, 1)
        self.assertEqual(dict(result.final_placements)["out"], p1)
        self.assertEqual(result.stats.pruned_labels, 1)

    def test_two_kernel_four_tensor_uses_full_per_tensor_domains(self):
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 32, "K": 64}, "dtype": "bf16"},
                {"id": "w", "shape": {"K": 64, "N": 128}, "dtype": "bf16",
                 "role": "parameter"},
                {"id": "h", "shape": {"M": 32, "N": 128}, "dtype": "bf16"},
                {"id": "y", "shape": {"M": 32, "N": 128}, "dtype": "bf16",
                 "role": "output"},
            ],
            "kernels": [
                {"id": "matmul", "operation": "matmul", "inputs": ["x", "w"],
                 "outputs": ["h"]},
                {"id": "silu", "operation": "silu", "inputs": ["h"],
                 "outputs": ["y"]},
            ],
            "graph_inputs": ["x", "w"],
            "graph_outputs": ["y"],
            "initial_placements": {},
        })
        domains = EnumeratedPhysicalPlacementDomainProvider(
            row_col_reference_domain()
        )
        by_id = problem.tensors_by_id
        x_domain = domains.placements_for(by_id["x"])
        w_domain = domains.placements_for(by_id["w"])
        h_domain = domains.placements_for(by_id["h"])
        y_domain = domains.placements_for(by_id["y"])
        x_dram = x_domain[0]
        w_dram = w_domain[0]
        y_dram = y_domain[0]
        problem = type(problem)(
            problem.tensors,
            problem.kernels,
            problem.graph_inputs,
            problem.graph_outputs,
            (("x", x_dram), ("w", w_dram)),
            (("y", y_dram),),
        )

        class Cost:
            def evaluate_fixed_inputs(
                self, kernel, tensors, inventory, artifacts, selected,
            ):
                if kernel.id == "matmul":
                    if selected != {"x": x_dram, "w": w_dram}:
                        return (PhysicalKernelCostResult(False),)
                    return tuple(
                        PhysicalKernelCostResult(
                            True, index + 1, (("h", placement),)
                        )
                        for index, placement in enumerate(h_domain)
                    )
                current = inventory["h"]
                if selected["h"] != current:
                    return (PhysicalKernelCostResult(False),)
                index = h_domain.index(current)
                return (PhysicalKernelCostResult(
                    True, 2 * (len(h_domain) - index - 1), (("y", y_dram),)
                ),)

        result = optimize_physical_placements(problem, domains, Cost())

        self.assertEqual(
            (len(x_domain), len(w_domain), len(h_domain), len(y_domain)),
            (13, 13, 13, 13),
        )
        self.assertEqual(result.stats.input_combinations, 338)
        self.assertEqual(result.stats.cost_queries, 338)
        self.assertEqual(result.stats.peak_labels, 13)
        self.assertEqual(result.total_latency_ns, 13)
        self.assertEqual(
            dict(result.decisions[0].output_placements)["h"], h_domain[-1]
        )

    def test_empty_block_returns_initial_graph_output(self):
        p0 = _placement("p0")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [{"id": "x", "shape": {"M": 1}, "dtype": "bf16"}],
            "kernels": [],
            "graph_inputs": ["x"],
            "graph_outputs": ["x"],
            "initial_placements": {"x": p0.to_dict()},
        })

        result = optimize_physical_placements(
            problem, _StaticDomains({"x": (p0,)}), object()
        )

        self.assertEqual(result.total_latency_ns, 0)
        self.assertEqual(result.final_placements, (("x", p0),))
        self.assertEqual(result.decisions, ())

    def test_output_frontier_merges_equal_physical_state(self):
        p0 = _placement("p0")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "out", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [{"id": "k", "operation": "k", "inputs": ["x"],
                         "outputs": ["out"]}],
            "graph_inputs": ["x"],
            "graph_outputs": ["out"],
            "initial_placements": {"x": p0.to_dict()},
        })

        class Cost:
            def evaluate_fixed_inputs(self, *args):
                return (
                    PhysicalKernelCostResult(True, 9, (("out", p0),)),
                    PhysicalKernelCostResult(True, 4, (("out", p0),)),
                )

        result = optimize_physical_placements(
            problem, _StaticDomains({"x": (p0,), "out": (p0,)}), Cost()
        )

        self.assertEqual(result.total_latency_ns, 4)
        self.assertEqual(result.stats.merged_states, 1)

    def test_dp_keeps_locally_slower_globally_better_placement(self):
        p0, p1 = _placement("p0"), _placement("p1")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "middle", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "out", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [
                {"id": "produce", "operation": "produce", "inputs": ["x"],
                 "outputs": ["middle"]},
                {"id": "consume", "operation": "consume", "inputs": ["middle"],
                 "outputs": ["out"]},
            ],
            "graph_inputs": ["x"],
            "graph_outputs": ["out"],
            "initial_placements": {"x": p0.to_dict()},
            "required_output_placements": {"out": p0.to_dict()},
        })

        class Cost:
            def evaluate_fixed_inputs(
                self, kernel, tensors, inventory, artifacts, selected,
            ):
                if kernel.id == "produce":
                    if selected["x"] != p0:
                        return (PhysicalKernelCostResult(
                            False, diagnostics=("input conversion unavailable",)
                        ),)
                    return (
                        PhysicalKernelCostResult(True, 10, (("middle", p0),)),
                        PhysicalKernelCostResult(True, 12, (("middle", p1),)),
                    )
                current = inventory["middle"]
                if selected["middle"] != current:
                    return (PhysicalKernelCostResult(
                        False, diagnostics=("input conversion unavailable",)
                    ),)
                return (PhysicalKernelCostResult(
                    True, 100 if current == p0 else 1, (("out", p0),)
                ),)

        result = optimize_physical_placements(
            problem,
            _StaticDomains({name: (p0, p1) for name in ("x", "middle", "out")}),
            Cost(),
        )

        self.assertEqual(result.total_latency_ns, 13)
        self.assertEqual(
            dict(result.decisions[0].output_placements)["middle"], p1
        )
        self.assertEqual(result.stats.input_combinations, 6)
        self.assertEqual(result.stats.cost_queries, 6)
        self.assertEqual(result.stats.infeasible_queries, 3)
        self.assertEqual(result.stats.peak_labels, 2)

    def test_two_inputs_enumerate_cartesian_domain(self):
        p0, p1 = _placement("p0"), _placement("p1")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "a", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "b", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "out", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [{"id": "join", "operation": "join",
                         "inputs": ["a", "b"], "outputs": ["out"]}],
            "graph_inputs": ["a", "b"],
            "graph_outputs": ["out"],
            "initial_placements": {"a": p0.to_dict(), "b": p0.to_dict()},
        })
        seen = []

        class Cost:
            def evaluate_fixed_inputs(
                self, kernel, tensors, inventory, artifacts, selected,
            ):
                seen.append(tuple(sorted(selected.items())))
                if set(selected.values()) != {p0}:
                    return (PhysicalKernelCostResult(False),)
                return (PhysicalKernelCostResult(True, 1, (("out", p0),)),)

        result = optimize_physical_placements(
            problem,
            _StaticDomains({"a": (p0, p1), "b": (p0, p1), "out": (p0, p1)}),
            Cost(),
        )

        self.assertEqual(len(seen), 4)
        self.assertEqual(result.stats.input_combinations, 4)
        self.assertEqual(result.total_latency_ns, 1)

    def test_next_state_uses_actual_retained_input_not_requested_input(self):
        p0, p1 = _placement("p0"), _placement("p1")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "h", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "y", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [
                {"id": "first", "operation": "first", "inputs": ["x"],
                 "outputs": ["h"]},
                {"id": "second", "operation": "second", "inputs": ["x", "h"],
                 "outputs": ["y"]},
            ],
            "graph_inputs": ["x"],
            "graph_outputs": ["y"],
            "initial_placements": {"x": p0.to_dict()},
        })
        second_sources = []

        class Cost:
            def evaluate_fixed_inputs(
                self, kernel, tensors, inventory, artifacts, selected,
            ):
                if kernel.id == "first":
                    if selected["x"] != p1:
                        return (PhysicalKernelCostResult(False),)
                    # p1 was consumed as a streamed view; x remains at p0.
                    return (PhysicalKernelCostResult(
                        True, 1, (("h", p0),),
                        retained_input_placements=(("x", p0),),
                    ),)
                second_sources.append(dict(inventory))
                if selected == {"x": p0, "h": p0}:
                    return (PhysicalKernelCostResult(
                        True, 1, (("y", p0),), retained_input_placements=(
                            ("x", p0), ("h", p0)
                        ),
                    ),)
                return (PhysicalKernelCostResult(False),)

        result = optimize_physical_placements(
            problem,
            _StaticDomains({name: (p0, p1) for name in ("x", "h", "y")}),
            Cost(),
        )

        self.assertEqual(result.total_latency_ns, 2)
        self.assertTrue(second_sources)
        self.assertTrue(all(source["x"] == p0 for source in second_sources))
        self.assertEqual(
            dict(result.decisions[0].selected_input_placements)["x"], p1
        )
        self.assertEqual(
            dict(result.decisions[0].retained_input_placements)["x"], p0
        )

    def test_live_initial_tensor_and_previous_output_reach_next_query(self):
        p0 = _placement("p0")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "bias", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "h", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "y", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [
                {"id": "produce", "operation": "produce", "inputs": ["x"],
                 "outputs": ["h"]},
                {"id": "consume", "operation": "consume",
                 "inputs": ["h", "bias"], "outputs": ["y"]},
            ],
            "graph_inputs": ["x", "bias"],
            "graph_outputs": ["y"],
            "initial_placements": {"x": p0.to_dict(), "bias": p0.to_dict()},
        })
        observed = []

        class Cost:
            def evaluate_fixed_inputs(
                self, kernel, tensors, inventory, artifacts, selected,
            ):
                if kernel.id == "produce":
                    return (PhysicalKernelCostResult(
                        True, 1, (("h", p0),),
                        retained_input_placements=(("x", p0),),
                    ),)
                observed.append(dict(inventory))
                return (PhysicalKernelCostResult(
                    True, 1, (("y", p0),), retained_input_placements=(
                        ("h", p0), ("bias", p0)
                    ),
                ),)

        optimize_physical_placements(
            problem,
            _StaticDomains({name: (p0,) for name in ("x", "bias", "h", "y")}),
            Cost(),
        )

        self.assertEqual(set(observed[0]), {"bias", "h"})

    def test_changed_retained_placement_invalidates_old_artifact(self):
        p0, p1 = _placement("p0"), _placement("p1")
        old_custody = object()
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": name, "shape": {"M": 1}, "dtype": "bf16"}
                for name in ("x", "h", "middle", "y")
            ],
            "kernels": [
                {"id": "produce", "operation": "produce",
                 "inputs": ["x"], "outputs": ["h"]},
                {"id": "move", "operation": "move",
                 "inputs": ["h"], "outputs": ["middle"]},
                {"id": "consume", "operation": "consume",
                 "inputs": ["h", "middle"], "outputs": ["y"]},
            ],
            "graph_inputs": ["x"],
            "graph_outputs": ["y"],
            "initial_placements": {"x": p0.to_dict()},
        })
        observed = []

        class Cost:
            @staticmethod
            def state_signature(placements, artifacts):
                return tuple(sorted(placements.items())), tuple(sorted(
                    (name, id(value)) for name, value in artifacts.items()
                ))

            def evaluate_fixed_inputs(
                self, kernel, tensors, inventory, artifacts, selected,
            ):
                if kernel.id == "produce":
                    return (PhysicalKernelCostResult(
                        True, 1, (("h", p0),), (("h", old_custody),),
                        retained_input_placements=(("x", p0),),
                    ),)
                if kernel.id == "move":
                    if selected["h"] != p1:
                        return (PhysicalKernelCostResult(False),)
                    return (PhysicalKernelCostResult(
                        True, 1, (("middle", p0),),
                        retained_input_placements=(("h", p1),),
                    ),)
                observed.append(dict(artifacts))
                return (PhysicalKernelCostResult(
                    True, 1, (("y", p0),), retained_input_placements=(
                        ("h", p1), ("middle", p0),
                    ),
                ),)

        result = optimize_physical_placements(
            problem,
            _StaticDomains({
                name: (p0, p1) for name in ("x", "h", "middle", "y")
            }),
            Cost(),
        )

        self.assertEqual(result.total_latency_ns, 3)
        self.assertTrue(observed)
        self.assertTrue(all("h" not in artifacts for artifacts in observed))

    def test_initial_placement_must_belong_to_domain(self):
        p0, p1 = _placement("p0"), _placement("p1")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [{"id": "x", "shape": {"M": 1}, "dtype": "bf16"}],
            "kernels": [],
            "graph_inputs": ["x"],
            "graph_outputs": ["x"],
            "initial_placements": {"x": p0.to_dict()},
        })

        with self.assertRaisesRegex(ValueError, "outside its domain"):
            optimize_physical_placements(
                problem, _StaticDomains({"x": (p1,)}), object()
            )

    def test_empty_domain_fails_before_search(self):
        p0 = _placement("p0")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [{"id": "x", "shape": {"M": 1}, "dtype": "bf16"}],
            "kernels": [],
            "graph_inputs": ["x"],
            "graph_outputs": ["x"],
            "initial_placements": {"x": p0.to_dict()},
        })

        with self.assertRaisesRegex(ValueError, "empty physical placement domain"):
            optimize_physical_placements(problem, _StaticDomains({"x": ()}), object())

    def test_no_feasible_query_fails_at_kernel_boundary(self):
        p0 = _placement("p0")
        problem = parse_problem({
            "schema_version": 1,
            "tensors": [
                {"id": "x", "shape": {"M": 1}, "dtype": "bf16"},
                {"id": "out", "shape": {"M": 1}, "dtype": "bf16"},
            ],
            "kernels": [{"id": "k", "operation": "k", "inputs": ["x"],
                         "outputs": ["out"]}],
            "graph_inputs": ["x"],
            "graph_outputs": ["out"],
            "initial_placements": {"x": p0.to_dict()},
        })

        class Cost:
            def evaluate_fixed_inputs(self, *args):
                return (PhysicalKernelCostResult(False),)

        with self.assertRaisesRegex(ValueError, "no feasible physical transition"):
            optimize_physical_placements(
                problem, _StaticDomains({"x": (p0,), "out": (p0,)}), Cost()
            )


if __name__ == "__main__":
    unittest.main()
