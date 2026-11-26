"""Run whole-program XPU baselines for the placement block suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from examples.pytorch_placement_blocks import BLOCK_CASES, export_block
from tensor_placement_optimizer.backends.xpu import XpuOptimizationSession
from tensor_placement_optimizer.request import parse_optimization_request


ROOT = Path(__file__).resolve().parents[1]


def run_case(name: str, artifact_dir: Path) -> dict:
    pt2_path = export_block(name, artifact_dir / f"{name}.pt2")
    request = parse_optimization_request(
        {"schema_version": 2, "source": str(pt2_path), "hardware": "A4E"}
    )
    session = XpuOptimizationSession.from_request(
        request, source_root=ROOT / "third_party" / "xpu-simulator"
    )
    candidates = session.evaluate_whole_program()
    feasible = [candidate for candidate in candidates if candidate.feasible]
    winner = min(feasible, key=lambda candidate: candidate.latency_ns) if feasible else None
    return {
        "block": name,
        "operation_count": session.summary()["operation_count"],
        "candidates": [
            {
                "plan_id": candidate.plan_id,
                "feasible": candidate.feasible,
                "latency_ns": candidate.latency_ns,
                "diagnostic": candidate.diagnostic,
                "selected_recipes": candidate.selected_recipes,
            }
            for candidate in candidates
        ],
        "winner": None if winner is None else {
            "plan_id": winner.plan_id,
            "latency_ns": winner.latency_ns,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "blocks",
        nargs="*",
        choices=[case.name for case in BLOCK_CASES],
        default=None,
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=ROOT / "build" / "pytorch-placement-baselines",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    blocks = args.blocks or [case.name for case in BLOCK_CASES]
    results = []
    for name in blocks:
        print(f"evaluating {name}...", flush=True)
        result = run_case(name, args.artifact_dir)
        results.append(result)
        print(json.dumps(result["winner"], sort_keys=True), flush=True)

    payload = {"kind": "whole_program_xpu_baseline", "results": results}
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
