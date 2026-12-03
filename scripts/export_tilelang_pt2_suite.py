from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

import export_real_blocks_pt2 as real_blocks
import tilelang_projection_norm_projection as projection_norm


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision(repository: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _outputs(value):
    return value if isinstance(value, tuple) else (value,)


def _verify_round_trip(module, inputs, path: Path) -> None:
    expected = _outputs(module.eval()(*inputs))
    actual = _outputs(torch.export.load(path).module()(*inputs))
    if len(expected) != len(actual):
        raise ValueError(f"{path.name}: output count changed after PT2 reload")
    for expected_value, actual_value in zip(expected, actual, strict=True):
        torch.testing.assert_close(actual_value, expected_value)


def export_suite(samples_root: Path, output_dir: Path) -> dict:
    samples_root = samples_root.resolve()
    output_dir = output_dir.resolve()
    if not (samples_root / "samples").is_dir():
        raise ValueError(f"invalid tilelang-samples root: {samples_root}")
    output_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    for case in real_blocks.CASES:
        source = samples_root / case.source
        if not source.is_file():
            raise FileNotFoundError(source)
        pt2 = real_blocks.export_case(case, output_dir)
        module = case.factory().eval()
        inputs = case.inputs()
        _verify_round_trip(module, inputs, pt2)
        outputs = _outputs(module(*inputs))
        cases.append({
            "id": case.name,
            "source": str(source.relative_to(samples_root)),
            "source_sha256": _sha256(source),
            "semantic_adapter": "examples/export_real_blocks_pt2.py",
            "pt2": pt2.name,
            "pt2_sha256": _sha256(pt2),
            "logical_kernels": list(case.logical_kernels),
            "inputs": [
                {
                    "name": name,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                }
                for name, tensor in zip(case.input_axes, inputs, strict=True)
            ],
            "outputs": [
                {
                    "name": name,
                    "shape": list(shape),
                    "dtype": str(output.dtype),
                }
                for (name, shape), output in zip(
                    case.outputs, outputs, strict=True
                )
            ],
            "gem5_runner": None,
            "gem5_status": "pending_rewritten_tilelang_runner",
        })

    projection_source = (
        samples_root
        / "samples/placement_optimizer_blocks/projection_norm_projection.py"
    )
    projection_runner = (
        samples_root
        / "samples/placement_optimizer_blocks/test_baseline_gem5.py"
    )
    for path in (projection_source, projection_runner):
        if not path.is_file():
            raise FileNotFoundError(path)
    projection_pt2 = projection_norm.export_pt2(
        output_dir / "projection_norm_projection.pt2"
    )
    projection_inputs = projection_norm.example_inputs()
    _verify_round_trip(
        projection_norm.ProjectionNormProjection(),
        projection_inputs,
        projection_pt2,
    )
    projection_outputs = _outputs(
        projection_norm.ProjectionNormProjection().eval()(*projection_inputs)
    )
    cases.append({
        "id": "projection_norm_projection",
        "source": str(projection_source.relative_to(samples_root)),
        "source_sha256": _sha256(projection_source),
        "semantic_adapter": "examples/tilelang_projection_norm_projection.py",
        "pt2": projection_pt2.name,
        "pt2_sha256": _sha256(projection_pt2),
        "logical_kernels": [
            "projection_in",
            "residual_rmsnorm",
            "projection_out",
        ],
        "inputs": [
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
            }
            for name, tensor in zip(
                ("x", "residual"), projection_inputs, strict=True
            )
        ],
        "outputs": [
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
            }
            for name, tensor in zip(
                ("output", "new_residual"), projection_outputs, strict=True
            )
        ],
        "gem5_runner": str(projection_runner.relative_to(samples_root)),
        "gem5_status": "existing_baseline_51038_cycles",
    })

    manifest = {
        "schema_version": 1,
        "tilelang_repository": str(samples_root),
        "tilelang_revision": _git_revision(samples_root),
        "scope": (
            "Audited semantic conversion to PT2. This does not claim an "
            "automatic parser for arbitrary TileLang."
        ),
        "case_count": len(cases),
        "cases": cases,
    }
    destination = output_dir / "tilelang_pt2_suite.json"
    destination.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export audited TileLang experiment cases to PT2"
    )
    parser.add_argument(
        "--samples-root",
        type=Path,
        default=ROOT.parent / "projects" / "tilelang-samples",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "tilelang-pt2-suite",
    )
    args = parser.parse_args()
    result = export_suite(args.samples_root, args.output_dir)
    print(json.dumps({
        "output": str(args.output_dir.resolve() / "tilelang_pt2_suite.json"),
        "tilelang_revision": result["tilelang_revision"],
        "case_count": result["case_count"],
        "cases": [case["id"] for case in result["cases"]],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
