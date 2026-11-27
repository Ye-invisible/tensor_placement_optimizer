from itertools import product

from tensor_placement_optimizer.backends.mimic_placed_block import (
    InvalidPlacementRequest,
    MimicCustodyHandle,
    MimicHardwareReference,
    MimicPlacedBlockCostModel,
    SemanticPlacedBlock,
    SourceInventoryEntry,
    UnsupportedPlacementContract,
    open_placed_block,
)
from tensor_placement_optimizer.fixed_baseline import (
    FixedPlacementStep,
    execute_fixed_placement_plan,
)
from tensor_placement_optimizer.io import parse_problem
from tensor_placement_optimizer.model import Placement
from tensor_placement_optimizer.physical_dp import optimize_physical_placements


class Domains:
    def __init__(self, values):
        self.values = values

    def placements_for(self, tensor):
        return self.values[tensor.id]


def placement(name):
    return Placement("mimic", name)


def problem_and_domains():
    p0, p1 = placement("p0"), placement("p1")
    problem = parse_problem({
        "schema_version": 1,
        "tensors": [
            {"id": "x", "shape": {"M": 8}, "dtype": "bf16"},
            {"id": "h", "shape": {"M": 8}, "dtype": "bf16"},
            {"id": "y", "shape": {"M": 8}, "dtype": "bf16"},
        ],
        "kernels": [
            {"id": "k0", "operation": "linear", "inputs": ["x"], "outputs": ["h"]},
            {"id": "k1", "operation": "silu", "inputs": ["h"], "outputs": ["y"]},
        ],
        "graph_inputs": ["x"],
        "graph_outputs": ["y"],
        "initial_placements": {"x": p0.to_dict()},
    })
    values = {name: (p0, p1) for name in ("x", "h", "y")}
    return problem, Domains(values), values


def test_same_request_replays_identically_and_records_custody():
    problem, _domains, values = problem_and_domains()
    model = MimicPlacedBlockCostModel(values, seed=17)
    kernel = problem.kernels[0]
    args = (kernel, problem.tensors_by_id, {"x": values["x"][0]}, {}, {"x": values["x"][1]})

    first = model.evaluate_fixed_inputs(*args)
    second = model.evaluate_fixed_inputs(*args)

    assert first == second
    assert model.records[0] == model.records[1]
    assert all(
        isinstance(handle, MimicCustodyHandle)
        for result in first for _name, handle in result.retained_artifacts
    )
    assert {
        handle.cache_key
        for result in first for _name, handle in result.retained_artifacts
    } <= {"0", "1"}
    record = model.records_as_dicts()[0]
    assert record["kernel_id"] == "k0"
    assert record["results"]


def test_strict_session_api_returns_frontier_and_honors_requested_outputs():
    problem, _domains, values = problem_and_domains()
    session = open_placed_block(
        SemanticPlacedBlock(problem.kernels[0], problem.tensors_by_id),
        MimicHardwareReference(values, seed=17),
    )
    source = {"x": SourceInventoryEntry(values["x"][0])}

    frontier = session.evaluate(
        source_inventory=source,
        requested_inputs={"x": values["x"][1]},
        requested_outputs=None,
    )
    constrained = session.evaluate(
        source_inventory=source,
        requested_inputs={"x": values["x"][1]},
        requested_outputs={"h": values["h"][1]},
    )

    assert {result.outputs["h"].placement for result in frontier} == set(values["h"])
    assert len(constrained) == 1
    assert constrained[0].outputs["h"].placement == values["h"][1]
    assert constrained[0].outputs["h"].custody.cache_key
    assert set(constrained[0].retained_inputs) == {"x"}


def test_strict_session_api_raises_typed_contract_errors():
    problem, _domains, values = problem_and_domains()
    session = open_placed_block(
        SemanticPlacedBlock(problem.kernels[0], problem.tensors_by_id),
        MimicHardwareReference(values),
    )
    try:
        session.evaluate({}, {"x": values["x"][0]})
        assert False, "missing source inventory must fail"
    except InvalidPlacementRequest:
        pass
    try:
        session.evaluate(
            {"x": SourceInventoryEntry(placement("unknown"))},
            {"x": values["x"][0]},
        )
        assert False, "unsupported source placement must fail"
    except UnsupportedPlacementContract:
        pass


def test_exact_dp_matches_independent_exhaustive_fixed_plan_oracle():
    problem, domains, values = problem_and_domains()
    for seed in range(20):
        dp_model = MimicPlacedBlockCostModel(values, seed=seed)
        dp = optimize_physical_placements(problem, domains, dp_model)

        totals = []
        for requested0, output0, requested1, output1 in product(
            values["x"], values["h"], values["h"], values["y"]
        ):
            oracle_model = MimicPlacedBlockCostModel(values, seed=seed)
            plan = (
                FixedPlacementStep("k0", (("x", requested0),), (("h", output0),)),
                FixedPlacementStep("k1", (("h", requested1),), (("y", output1),)),
            )
            totals.append(execute_fixed_placement_plan(
                problem, oracle_model, plan
            ).total_latency_ns)

        assert dp.total_latency_ns == min(totals), f"seed={seed}"
