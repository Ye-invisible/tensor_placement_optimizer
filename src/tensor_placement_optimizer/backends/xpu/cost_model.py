from __future__ import annotations

import sys
from dataclasses import dataclass
from math import prod
from pathlib import Path

from .evaluator import XpuBoundaryArtifact, evaluate_dram_transition
from .placement import parse_placement
from .search_space import XpuAxisPlacementSearchSpace
from ...model import InputPreparationCost


XPU_REVISION = "d7e7c796ff6bffb066a7c502289155a20b6ca68f"
XPU_ADAPTER_VERSION = "xpu-placed-block/1"


@dataclass(frozen=True)
class XpuBackendConfig:
    source_root: Path
    hardware_id: str
    scheduler: str = "greedy"
    base_alignment_bytes: int = 64

    def validate(self) -> None:
        import subprocess

        root = self.source_root.resolve()
        if not (root / "xpu_roofline").is_dir() or not (root / "examples").is_dir():
            raise ValueError(f"invalid XPU source root: {root}")
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if revision != XPU_REVISION:
            raise ValueError(
                f"XPU revision {revision} does not match pinned {XPU_REVISION}"
            )
        tracked_changes = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if tracked_changes:
            raise ValueError(
                "pinned XPU source has tracked worktree changes; adapter requires "
                "an unmodified checkout"
            )
        if self.hardware_id not in {"A4E", "A4S"}:
            raise ValueError(
                "the validated XPU cost model supports A4E and A4S only"
            )
        if self.scheduler != "greedy":
            raise ValueError(f"unsupported XPU scheduler {self.scheduler!r}")
        if (type(self.base_alignment_bytes) is not int
                or self.base_alignment_bytes <= 0):
            raise ValueError("XPU source alignment must be a positive integer")


class XpuCostModel:
    """Backend-neutral contract implemented with pinned XPU internals."""

    def __init__(self, config: XpuBackendConfig) -> None:
        config.validate()
        self.config = config
        source = str(config.source_root.resolve())
        loaded = sys.modules.get("xpu_roofline")
        if loaded is not None:
            loaded_path = Path(loaded.__file__).resolve()
            if not loaded_path.is_relative_to(Path(source)):
                raise ValueError(
                    f"xpu_roofline is already loaded from {loaded_path}, not {source}"
                )
        if source not in sys.path:
            sys.path.insert(0, source)
        import xpu_roofline
        from xpu_roofline.application import build_example_extensions

        loaded_path = Path(xpu_roofline.__file__).resolve()
        if not loaded_path.is_relative_to(Path(source)):
            raise ValueError(f"xpu_roofline resolved from {loaded_path}, not {source}")
        self._cache = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._extensions = build_example_extensions(
            self.config.source_root.resolve() / "examples"
        )
        self._memory_capacities = None
        self.search_space = XpuAxisPlacementSearchSpace()

    @property
    def identity(self) -> str:
        return f"xpu-2.7.0-{XPU_REVISION[:12]}-{XPU_ADAPTER_VERSION.rsplit('/', 1)[-1]}"

    def prepare_inputs(
        self, kernel, tensors, input_placements, input_artifacts,
        requested_input_placements,
    ):
        if requested_input_placements != input_placements:
            return InputPreparationCost(
                False, diagnostics=("XPU placement conversion is not cataloged",)
            )
        return InputPreparationCost(
            True,
            input_placements=tuple(sorted(input_placements.items())),
            input_artifacts=tuple(sorted(input_artifacts.items())),
        )

    @property
    def statistics(self):
        return {
            "evaluation_cache_entries": len(self._cache),
            "evaluation_cache_hits": self._cache_hits,
            "evaluation_cache_misses": self._cache_misses,
        }

    def state_signature(self, placements, artifacts):
        artifact_keys = []
        for tensor_id, artifact in artifacts.items():
            if not isinstance(artifact, XpuBoundaryArtifact):
                raise ValueError("XPU state contains a foreign backend artifact")
            artifact_keys.append((tensor_id, artifact.cache_key))
        return (
            tuple(sorted(placements.items())),
            tuple(sorted(artifact_keys)),
        )

    def evaluate(
        self, kernel, tensors, input_placements, input_artifacts,
        requested_output_placements,
    ):
        return self._evaluate_fixed(
            kernel, tensors, input_placements, input_artifacts,
            requested_output_placements, mapping_handle=None,
        )

    def _evaluate_fixed(
        self, kernel, tensors, input_placements, input_artifacts,
        requested_output_placements, *, mapping_handle,
    ):
        artifact_key = tuple(sorted(
            (identity, artifact.cache_key)
            for identity, artifact in input_artifacts.items()
            if isinstance(artifact, XpuBoundaryArtifact)
        ))
        if len(artifact_key) != len(input_artifacts):
            raise ValueError("XPU cost model received a foreign backend artifact")
        key = (
            kernel,
            tuple(sorted((identity, tensors[identity]) for identity in (*kernel.inputs, *kernel.outputs))),
            tuple(sorted(input_placements.items())),
            artifact_key,
            tuple(sorted(requested_output_placements.items())),
            mapping_handle["plan_id"] if mapping_handle else "auto",
        )
        cached = self._cache.get(key)
        if cached is not None:
            self._cache_hits += 1
            return cached
        self._cache_misses += 1
        result = evaluate_dram_transition(
            extensions=self._extensions,
            hardware_id=self.config.hardware_id,
            scheduler=self.config.scheduler,
            kernel=kernel,
            tensors=tensors,
            input_placements=input_placements,
            input_artifacts=input_artifacts,
            requested_output_placements=requested_output_placements,
            mapping_handle=mapping_handle,
        )
        self._cache[key] = result
        return result

    def validate_live_state(self, tensors, placements, artifacts):
        capacities = self._resolved_memory_capacities()
        usage = {}
        from xpu_roofline.contracts import bytes_per_element

        for tensor_id, placement in placements.items():
            tensor = tensors[tensor_id]
            spec = parse_placement(placement, tensor)
            if spec.memory.tier != "rsram":
                continue
            artifact = artifacts.get(tensor_id)
            if isinstance(artifact, XpuBoundaryArtifact) and artifact.resident_bytes:
                for memory, extent in artifact.resident_bytes:
                    if memory not in capacities:
                        return False
                    usage[memory] = usage.get(memory, 0) + extent
                continue
            element_bytes = bytes_per_element(tensor.dtype)
            total_bytes = prod(extent for _axis, extent in tensor.shape) * element_bytes
            if total_bytes != int(total_bytes):
                return False
            total_bytes = int(total_bytes)
            if spec.memory.owner == "cluster_r0c0":
                usage["cluster_r0c0/rsram"] = (
                    usage.get("cluster_r0c0/rsram", 0) + total_bytes
                )
            elif (spec.memory.owner == "all_cores"
                    and spec.sharding.core_placement.count("core") == 1):
                if total_bytes % 16:
                    return False
                per_member = total_bytes // 16
                for row in range(4):
                    for column in range(4):
                        memory = f"cluster_r{row}c{column}/rsram"
                        usage[memory] = usage.get(memory, 0) + per_member
            else:
                return False
        return all(used <= capacities[memory] for memory, used in usage.items())

    def _resolved_memory_capacities(self):
        if self._memory_capacities is not None:
            return self._memory_capacities
        from xpu_roofline.application.imported_card_execution import resolve_card_hardware

        hardware = resolve_card_hardware(
            self._extensions.resolution_session(),
            {"$ref": {"provider": "examples", "id": self.config.hardware_id}},
        ).hardware
        self._memory_capacities = {
            f"cluster_r{row}c{column}/rsram": hardware.topology.memory(
                f"cluster_r{row}c{column}/rsram"
            ).capacity_bytes
            for row in range(4) for column in range(4)
        }
        return self._memory_capacities
