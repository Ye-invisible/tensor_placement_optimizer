from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


XPU_REVISION = "2a6d3a74a5390e781f654863e31f72f57cb5917a"


@dataclass(frozen=True)
class XpuBackendConfig:
    source_root: Path
    hardware_id: str
    scheduler: str = "greedy"

    def validate_revision(self) -> None:
        """Reject accidental use of a structurally different XPU checkout."""
        import subprocess

        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=self.source_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if revision != XPU_REVISION:
            raise ValueError(
                f"XPU revision {revision} does not match pinned {XPU_REVISION}"
            )


class XpuCostModel:
    """Reserved adapter boundary for XPU 2.6.6.

    The implementation will lower a KernelSpec to SemanticProgram, convert
    Placement values to BoundaryTensorState, and call
    schedule_imported_semantic_card. Keeping this class non-operational until
    one real kernel is validated prevents a synthetic cost path from being
    mistaken for XPU evidence.
    """

    def __init__(self, config: XpuBackendConfig) -> None:
        config.validate_revision()
        self.config = config

    @property
    def identity(self) -> str:
        return f"xpu-2.6.6-{XPU_REVISION[:12]}"

    def placements_for(self, tensor, *, kernel, output_index):
        raise NotImplementedError("XPU placement catalog mapping is not validated yet")

    def evaluate(self, kernel, tensors, input_placements, requested_output_placements):
        raise NotImplementedError("XPU SemanticProgram adapter is not validated yet")

