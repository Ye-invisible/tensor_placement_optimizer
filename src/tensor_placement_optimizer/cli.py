from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import yaml

from .backends import (
    AnalyticalCostModel, AxisAnalyticalCostModel, XpuBackendConfig, XpuCostModel,
)
from .io import load_problem
from .model import Placement, thaw
from .optimizer import optimize
from .request import parse_optimization_request


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Optimize cross-kernel tensor placements")
    parser.add_argument("problem")
    parser.add_argument(
        "--backend", choices=("analytical", "axis-analytical", "xpu"),
        default="analytical",
    )
    parser.add_argument("--output")
    parser.add_argument("--xpu-root", default="third_party/xpu-simulator")
    parser.add_argument("--hardware", default="A4E")
    parser.add_argument("--scheduler", choices=("greedy",), default="greedy")
    args = parser.parse_args(argv)
    problem_path = Path(args.problem)
    document = yaml.safe_load(problem_path.read_text(encoding="utf-8"))
    if isinstance(document, dict) and document.get("schema_version") == 2:
        from .backends.xpu import XpuOptimizationSession

        request = parse_optimization_request(
            document, base_dir=problem_path.resolve().parent
        )
        session = XpuOptimizationSession.from_request(
            request, source_root=Path(args.xpu_root)
        )
        selection = session.optimize()
        payload = {
            "schema_version": 2,
            "source": str(request.workload.path),
            "hardware": thaw(request.hardware_reference),
            "selected_kind": selection.selected_kind,
            "selected_plan_id": selection.selected_plan_id,
            "total_latency_ns": selection.total_latency_ns,
            "cuts": list(selection.cuts),
            "whole_program_candidates": [
                asdict(candidate) for candidate in selection.whole_program_candidates
            ],
            "segmented": _result_payload(selection.segmented_result),
            "kernel_cut": _result_payload(selection.kernel_cut_result),
            "intake": session.summary(),
            "mapping_coverage": session.mapping_coverage(),
        }
        return _write_payload(payload, args.output)

    problem = load_problem(problem_path)
    if args.backend == "xpu":
        cost_model = XpuCostModel(XpuBackendConfig(
            Path(args.xpu_root), args.hardware, args.scheduler,
        ))
    elif args.backend == "axis-analytical":
        cost_model = AxisAnalyticalCostModel()
    else:
        placements = tuple(dict.fromkeys(
            placement for _tensor, placement in problem.initial_placements
        ))
        if len(placements) == 1:
            placements += (Placement("analytical", "alternate", ()),)
        cost_model = AnalyticalCostModel(placements)
    result = optimize(problem, cost_model)
    payload = {
        "cost_model": cost_model.identity,
        "cost_model_stats": getattr(cost_model, "statistics", {}),
        **_result_payload(result),
    }
    return _write_payload(payload, args.output)


def _result_payload(result):
    if result is None:
        return None
    return {
        "total_latency_ns": result.total_latency_ns,
        "final_placements": {
            tensor_id: placement.to_dict()
            for tensor_id, placement in result.final_placements
        },
        "decisions": [
            {
                "kernel": decision.kernel_id,
                "mapping_contract_id": decision.mapping_contract_id,
                "mapping_handle": thaw(decision.mapping_handle),
                "latency_ns": decision.latency_ns,
                "preparation_latency_ns": decision.preparation_latency_ns,
                "inputs": {
                    key: value.to_dict() for key, value in decision.input_placements
                },
                "prepared_inputs": {
                    key: value.to_dict()
                    for key, value in decision.prepared_input_placements
                },
                "requested_outputs": {
                    key: value.to_dict() for key, value in decision.requested_outputs
                },
                "outputs": {
                    key: value.to_dict() for key, value in decision.output_placements
                },
                "metrics": thaw(decision.metrics),
                "preparation_metrics": thaw(decision.preparation_metrics),
                "evidence_digest": decision.evidence_digest,
                "preparation_evidence_digest": (
                    decision.preparation_evidence_digest
                ),
            }
            for decision in result.decisions
        ],
        "stats": asdict(result.stats),
        "diagnostics": list(result.diagnostics),
    }


def _write_payload(payload, output):
    encoded = json.dumps(payload, indent=2) + "\n"
    if output:
        Path(output).write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

