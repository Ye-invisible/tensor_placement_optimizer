from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

from tensor_placement_optimizer.backends.mimic_placed_block import (
    MimicPlacedBlockCostModel,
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


def main():
    parser = argparse.ArgumentParser(
        description="Generate reproducible mimic correctness and search evidence."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    if args.seeds <= 0:
        parser.error("--seeds must be positive")

    correctness = [_correctness_case(seed) for seed in range(args.seeds)]
    search = [_search_case(seed) for seed in range(args.seeds)]
    report = {
        "schema_version": 1,
        "provider": "mimic-placed-block-v1",
        "correctness": {
            "seed_count": args.seeds,
            "matched": sum(row["matched"] for row in correctness),
            "cases": correctness,
        },
        "search": {
            "seed_count": args.seeds,
            "beam_widths": [1, 2, 4],
            "cases": search,
            "summary": {
                str(width): _beam_summary(search, width)
                for width in (1, 2, 4)
            },
            "upper_bound": _bound_summary(search),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "correctness": (
            f"{report['correctness']['matched']}/{args.seeds}"
        ),
        "beam_summary": report["search"]["summary"],
        "upper_bound": report["search"]["upper_bound"],
    }, indent=2))


def _correctness_case(seed):
    problem, domains, values = _chain_problem(kernel_count=2, domain_size=2)
    exact_model = MimicPlacedBlockCostModel(values, seed=seed)
    exact = optimize_physical_placements(problem, domains, exact_model)
    oracle = _exhaustive_minimum(problem, values, seed)
    return {
        "seed": seed,
        "exact_latency_ns": exact.total_latency_ns,
        "oracle_latency_ns": oracle,
        "matched": exact.total_latency_ns == oracle,
        "queries": len(exact_model.records),
        "peak_labels": exact.stats.peak_labels,
        "merged_states": exact.stats.merged_states,
    }


def _search_case(seed):
    problem, domains, values = _chain_problem(kernel_count=4, domain_size=3)
    exact_model = MimicPlacedBlockCostModel(values, seed=seed)
    exact = optimize_physical_placements(problem, domains, exact_model)
    beams = {}
    for width in (1, 2, 4):
        model = MimicPlacedBlockCostModel(values, seed=seed)
        result = optimize_physical_placements(
            problem, domains, model, max_labels_per_stage=width
        )
        beams[str(width)] = {
            "latency_ns": result.total_latency_ns,
            "ratio_to_exact": result.total_latency_ns / exact.total_latency_ns,
            "queries": len(model.records),
            "peak_labels": result.stats.peak_labels,
            "pruned_labels": result.stats.pruned_labels,
        }
    baseline = beams["1"]["latency_ns"]
    bounded_model = MimicPlacedBlockCostModel(values, seed=seed)
    bounded = optimize_physical_placements(
        problem, domains, bounded_model, upper_bound_ns=baseline
    )
    return {
        "seed": seed,
        "exact": {
            "latency_ns": exact.total_latency_ns,
            "queries": len(exact_model.records),
            "peak_labels": exact.stats.peak_labels,
            "merged_states": exact.stats.merged_states,
        },
        "beams": beams,
        "bounded_exact": {
            "latency_ns": bounded.total_latency_ns,
            "queries": len(bounded_model.records),
            "bound_pruned_labels": bounded.stats.bound_pruned_labels,
            "same_optimum": bounded.total_latency_ns == exact.total_latency_ns,
        },
    }


def _chain_problem(kernel_count, domain_size):
    placements = tuple(
        Placement("mimic", f"p{index}") for index in range(domain_size)
    )
    names = tuple(f"v{index}" for index in range(kernel_count + 1))
    problem = parse_problem({
        "schema_version": 1,
        "tensors": [
            {"id": name, "shape": {"M": 8}, "dtype": "bf16"}
            for name in names
        ],
        "kernels": [{
            "id": f"k{index}",
            "operation": "mimic",
            "inputs": [names[index]],
            "outputs": [names[index + 1]],
        } for index in range(kernel_count)],
        "graph_inputs": [names[0]],
        "graph_outputs": [names[-1]],
        "initial_placements": {names[0]: placements[0].to_dict()},
    })
    values = {name: placements for name in names}
    return problem, Domains(values), values


def _exhaustive_minimum(problem, values, seed):
    domains = [
        tuple(product(values[kernel.inputs[0]], values[kernel.outputs[0]]))
        for kernel in problem.kernels
    ]
    totals = []
    for choices in product(*domains):
        model = MimicPlacedBlockCostModel(values, seed=seed)
        plan = tuple(
            FixedPlacementStep(
                kernel.id,
                ((kernel.inputs[0], requested),),
                ((kernel.outputs[0], output),),
            )
            for kernel, (requested, output) in zip(
                problem.kernels, choices, strict=True
            )
        )
        totals.append(
            execute_fixed_placement_plan(problem, model, plan).total_latency_ns
        )
    return min(totals)


def _beam_summary(cases, width):
    rows = [case["beams"][str(width)] for case in cases]
    ratios = [row["ratio_to_exact"] for row in rows]
    return {
        "exact_matches": sum(ratio == 1.0 for ratio in ratios),
        "mean_ratio_to_exact": sum(ratios) / len(ratios),
        "max_ratio_to_exact": max(ratios),
        "mean_queries": sum(row["queries"] for row in rows) / len(rows),
    }


def _bound_summary(cases):
    exact_queries = [case["exact"]["queries"] for case in cases]
    bounded = [case["bounded_exact"] for case in cases]
    bounded_queries = [row["queries"] for row in bounded]
    return {
        "same_optimum": sum(row["same_optimum"] for row in bounded),
        "mean_query_reduction": 1 - (
            sum(bounded_queries) / sum(exact_queries)
        ),
        "total_bound_pruned_labels": sum(
            row["bound_pruned_labels"] for row in bounded
        ),
    }


if __name__ == "__main__":
    main()
