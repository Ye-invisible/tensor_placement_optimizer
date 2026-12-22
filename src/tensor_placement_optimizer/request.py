from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from .model import FrozenValue, Placement, freeze


@dataclass(frozen=True)
class TorchExportWorkload:
    path: Path
    model_id: str
    input_shapes: tuple[tuple[str, tuple[int, ...]], ...]


@dataclass(frozen=True)
class RuntimeBoundary:
    initial_inventory: tuple[tuple[str, Placement], ...] = ()
    required_output_placements: tuple[tuple[str, Placement], ...] = ()


@dataclass(frozen=True)
class SearchRequest:
    mode: str = "exact"
    beam_width: int | None = None
    transition_alpha: float = 1.0


@dataclass(frozen=True)
class CutOverrides:
    force_cuts: tuple[str, ...] = ()
    forbid_cuts: tuple[str, ...] = ()


@dataclass(frozen=True)
class XpuOptimizationRequest:
    workload: TorchExportWorkload
    hardware_reference: FrozenValue
    scenario: FrozenValue
    runtime_boundary: RuntimeBoundary
    search: SearchRequest
    overrides: CutOverrides
    backend: str = "xpu"
    schema_version: int = 2
    initial_input_policy: str = "dram"
    output_policy: str = "gather"


def load_optimization_request(path: str | Path) -> XpuOptimizationRequest:
    source = Path(path)
    document = yaml.safe_load(source.read_text(encoding="utf-8"))
    return parse_optimization_request(document, base_dir=source.resolve().parent)


def parse_optimization_request(
    document: Mapping[str, Any], *, base_dir: Path | None = None,
) -> XpuOptimizationRequest:
    if not isinstance(document, Mapping) or document.get("schema_version") != 2:
        raise ValueError("optimization request requires schema_version: 2")
    allowed = {
        "schema_version", "source", "hardware", "scenario", "advanced",
        "initial_input_policy", "output_policy",
    }
    unknown = set(document) - allowed
    if unknown:
        raise ValueError(f"optimization request has unknown fields: {sorted(unknown)}")
    initial_input_policy = document.get("initial_input_policy", "dram")
    if initial_input_policy not in {"dram", "preplaced"}:
        raise ValueError("initial_input_policy must be dram or preplaced")
    output_policy = document.get("output_policy", "gather")
    if output_policy not in {"gather", "retain"}:
        raise ValueError("output_policy must be gather or retain")
    source_path = Path(_nonempty(document.get("source"), "source"))
    if base_dir is not None and not source_path.is_absolute():
        source_path = (base_dir / source_path).resolve()
    if source_path.suffix != ".pt2":
        raise ValueError("schema-v2 source must be a saved .pt2 artifact")

    hardware_value = document.get("hardware")
    if isinstance(hardware_value, str):
        reference = {"provider": "examples", "id": _nonempty(
            hardware_value, "hardware"
        )}
    else:
        hardware = _mapping(hardware_value, "hardware")
        if set(hardware) != {"reference"}:
            raise ValueError("hardware mapping requires one reference")
        reference = _mapping(hardware["reference"], "hardware.reference")
        if not reference:
            raise ValueError("hardware.reference cannot be empty")

    scenario = _mapping(document.get("scenario", {}), "scenario")
    advanced = _mapping(document.get("advanced", {}), "advanced")
    allowed_advanced = {
        "input_shapes", "initial_inventory", "required_output_placements",
        "search_mode", "beam_width", "transition_alpha", "force_cuts", "forbid_cuts",
    }
    if set(advanced) - allowed_advanced:
        raise ValueError("advanced has unknown fields")

    shapes = _mapping(advanced.get("input_shapes", {}), "advanced.input_shapes")
    input_shapes = []
    for name, raw_shape in sorted(shapes.items()):
        if (not isinstance(name, str) or not name
                or not isinstance(raw_shape, (list, tuple)) or not raw_shape
                or any(type(extent) is not int or extent <= 0 for extent in raw_shape)):
            raise ValueError("input_shapes requires named positive integer shapes")
        input_shapes.append((name, tuple(raw_shape)))

    runtime_boundary = RuntimeBoundary(
        _placements(advanced.get("initial_inventory", {}), "initial_inventory"),
        _placements(
            advanced.get("required_output_placements", {}),
            "required_output_placements",
        ),
    )

    mode = advanced.get("search_mode", "exact")
    if mode not in {"auto", "exact", "beam"}:
        raise ValueError("advanced.search_mode must be auto, exact, or beam")
    beam_width = advanced.get("beam_width")
    if ((mode == "beam") != (type(beam_width) is int and beam_width > 0)):
        raise ValueError("beam mode requires one positive beam_width")
    transition_alpha = advanced.get("transition_alpha", 1.0)
    if (isinstance(transition_alpha, bool)
            or not isinstance(transition_alpha, (int, float))
            or not 0.0 <= transition_alpha <= 1.0):
        raise ValueError("advanced.transition_alpha must be a number in [0, 1]")

    force = _names(advanced.get("force_cuts", ()), "force_cuts")
    forbid = _names(advanced.get("forbid_cuts", ()), "forbid_cuts")
    if set(force) & set(forbid):
        raise ValueError("one cut cannot be both forced and forbidden")

    return XpuOptimizationRequest(
        TorchExportWorkload(source_path, source_path.stem, tuple(input_shapes)),
        freeze(reference),
        freeze(scenario),
        runtime_boundary,
        SearchRequest(mode, beam_width, float(transition_alpha)),
        CutOverrides(force, forbid),
        initial_input_policy=initial_input_policy,
        output_policy=output_policy,
    )


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _placements(value: Any, label: str) -> tuple[tuple[str, Placement], ...]:
    rows = _mapping(value, f"runtime_boundary.{label}")
    return tuple(
        (name, Placement.from_dict(placement))
        for name, placement in sorted(rows.items())
    )


def _names(value: Any, label: str) -> tuple[str, ...]:
    if (not isinstance(value, (list, tuple))
            or any(not isinstance(name, str) or not name for name in value)
            or len(set(value)) != len(value)):
        raise ValueError(f"{label} must contain unique nonempty names")
    return tuple(value)
