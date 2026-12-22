"""Select a reproducible 16-row all-core GEMM placement matrix from a sweep."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.sweep.read_text())
    kernel, = payload["kernels"]
    all_core = [
        (index, row)
        for index, row in enumerate(kernel["results"])
        if all(value["storage_domain"] == "all-core-rsram"
               for value in row["inputs"].values())
    ]
    supported = [(index, row) for index, row in all_core if row["status"] == "supported"]
    if len(supported) != 10:
        raise ValueError(f"expected 10 supported all-core GEMM cases, found {len(supported)}")
    mesh_line = [
        (index, row) for index, row in all_core
        if any(value["mesh_placement"] == "mesh_as_line" for value in row["inputs"].values())
    ]
    gaps = [item for item in mesh_line if item[1]["status"] != "supported"]
    gaps.extend(
        item for item in all_core
        if item[1]["status"] != "supported" and item not in gaps
    )
    if len(gaps) < 6:
        raise ValueError("need six all-core contract-gap cases")
    selected = [*supported, *gaps[:6]]
    result = {
        "schema_version": 1,
        "source_sweep": str(args.sweep),
        "kernel": kernel["id"],
        "matrix_size": len(selected),
        "cases": [
            {"sweep_result_index": index, **row}
            for index, row in selected
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
