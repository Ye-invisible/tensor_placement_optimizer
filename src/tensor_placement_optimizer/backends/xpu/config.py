from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


XPU_REVISION = "caba33d3f2877aa2973ad7a019222bf336925956"
XPU_ADAPTER_VERSION = "xpu-placed-block/2"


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
                "the validated XPU placed-block adapter supports A4E and A4S only"
            )
        if self.scheduler != "greedy":
            raise ValueError(f"unsupported XPU scheduler {self.scheduler!r}")
        if (type(self.base_alignment_bytes) is not int
                or self.base_alignment_bytes <= 0):
            raise ValueError("XPU source alignment must be a positive integer")
