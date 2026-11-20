from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .backends import AnalyticalCostModel
from .io import load_problem
from .model import Placement, thaw
from .optimizer import optimize


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Optimize cross-kernel tensor placements")
    parser.add_argument("problem")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    problem = load_problem(args.problem)
    placements = tuple(dict.fromkeys(
        placement for _tensor, placement in problem.initial_placements
    ))
    if len(placements) == 1:
        placements += (Placement("analytical", "alternate", ()),)
    result = optimize(problem, AnalyticalCostModel(placements))
    payload = {
        "total_latency_ns": result.total_latency_ns,
        "final_placements": {
            tensor_id: placement.to_dict()
            for tensor_id, placement in result.final_placements
        },
        "decisions": [
            {
                "kernel": decision.kernel_id,
                "latency_ns": decision.latency_ns,
                "requested_outputs": {
                    key: value.to_dict() for key, value in decision.requested_outputs
                },
                "outputs": {
                    key: value.to_dict() for key, value in decision.output_placements
                },
                "metrics": thaw(decision.metrics),
                "evidence_digest": decision.evidence_digest,
            }
            for decision in result.decisions
        ],
        "stats": asdict(result.stats),
    }
    encoded = json.dumps(payload, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

