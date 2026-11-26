from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from .model import KernelSpec, OptimizationProblem, Placement, TensorSpec, freeze


def load_problem(path: str | Path) -> OptimizationProblem:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return parse_problem(document)


def parse_problem(document: Mapping[str, Any]) -> OptimizationProblem:
    if not isinstance(document, Mapping) or document.get("schema_version") != 1:
        raise ValueError("optimization input requires schema_version: 1")
    tensors = tuple(
        TensorSpec(
            id=str(item["id"]),
            shape=tuple((str(axis), int(size)) for axis, size in item["shape"].items()),
            dtype=str(item["dtype"]),
            role=str(item.get("role", "intermediate")),
            attributes=freeze(item.get("attributes", {})),
        )
        for item in _list(document, "tensors")
    )
    kernels = tuple(
        KernelSpec(
            id=str(item["id"]),
            operation=str(item["operation"]),
            inputs=tuple(map(str, item.get("inputs", ()))),
            outputs=tuple(map(str, item["outputs"])),
            attributes=freeze(item.get("attributes", {})),
        )
        for item in _list(document, "kernels")
    )
    initial = document.get("initial_placements")
    if not isinstance(initial, Mapping):
        raise ValueError("initial_placements must be a mapping")
    required_outputs = document.get("required_output_placements", {})
    if not isinstance(required_outputs, Mapping):
        raise ValueError("required_output_placements must be a mapping")
    return OptimizationProblem(
        tensors=tensors,
        kernels=kernels,
        graph_inputs=tuple(map(str, _list(document, "graph_inputs"))),
        graph_outputs=tuple(map(str, _list(document, "graph_outputs"))),
        initial_placements=tuple(
            (str(tensor_id), Placement.from_dict(value))
            for tensor_id, value in initial.items()
        ),
        required_output_placements=tuple(
            (str(tensor_id), Placement.from_dict(value))
            for tensor_id, value in required_outputs.items()
        ),
    )


def _list(mapping: Mapping[str, Any], key: str) -> list[Any]:
    value = mapping.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    return value

