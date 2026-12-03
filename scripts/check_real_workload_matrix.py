from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_matrix(matrix_path: Path) -> dict:
    root = matrix_path.resolve().parents[1]
    document = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 1:
        raise ValueError("real workload matrix requires schema_version: 1")
    workloads = document.get("workloads")
    if not isinstance(workloads, list) or not workloads:
        raise ValueError("real workload matrix requires workloads")

    seen = set()
    checked = []
    for workload in workloads:
        workload_id = workload.get("id")
        if not isinstance(workload_id, str) or not workload_id or workload_id in seen:
            raise ValueError("workload ids must be unique nonempty strings")
        seen.add(workload_id)
        pt2 = root / workload["pt2"]
        if not pt2.is_file():
            raise FileNotFoundError(pt2)
        baseline_name = workload.get("tilelang_baseline")
        baseline = root / baseline_name if baseline_name else None
        if baseline is not None and not baseline.is_file():
            raise FileNotFoundError(baseline)
        checked.append({
            "id": workload_id,
            "kind": workload["kind"],
            "pt2": str(pt2),
            "pt2_bytes": pt2.stat().st_size,
            "pt2_sha256": _sha256(pt2),
            "graph_outputs": workload["graph_outputs"],
            "claim_count": len(workload.get("claims", ())),
            "tilelang_baseline": str(baseline) if baseline else None,
        })

    algorithm = document.get("algorithm_runs", {})
    seeds = algorithm.get("seeds", ())
    modes = algorithm.get("modes", ())
    if len(set(seeds)) != len(seeds) or not modes:
        raise ValueError("algorithm runs require unique seeds and nonempty modes")
    return {
        "schema_version": 1,
        "matrix": str(matrix_path.resolve()),
        "workload_count": len(checked),
        "seed_count": len(seeds),
        "mode_count": len(modes),
        "planned_run_count": len(checked) * len(seeds) * len(modes),
        "workloads": checked,
        "evidence_rules": document.get("evidence_rules", ()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and inventory the real-workload experiment matrix"
    )
    parser.add_argument(
        "matrix",
        nargs="?",
        type=Path,
        default=Path("examples/real_workload_experiment_matrix.yaml"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = check_matrix(args.matrix)
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
