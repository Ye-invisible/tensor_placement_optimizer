from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json


ARCHLAB_VERSION = "2.7.2"
ARCHLAB_STABLE_SNAPSHOT = "0800d1fd55406f73c26b6a4000e2e6f20f457bca"
ARCHLAB_ADAPTER_VERSION = "archlab-placed-block/1"


@dataclass(frozen=True)
class ArchlabBackendConfig:
    """Pinned ArchLab release source used by the placement adapter."""

    source_root: Path
    hardware_id: str
    scheduler: str = "greedy"
    base_alignment_bytes: int = 64

    def validate(self) -> None:
        root = self.source_root.resolve()
        if not (root / "archlab").is_dir() or not (root / "examples").is_dir():
            raise ValueError(f"invalid ArchLab release source root: {root}")
        release_path = root / "RELEASE.json"
        if not release_path.is_file():
            raise ValueError(f"ArchLab release source lacks RELEASE.json: {root}")
        release = json.loads(release_path.read_text(encoding="utf-8"))
        if release.get("version") != ARCHLAB_VERSION:
            raise ValueError(
                f"ArchLab version {release.get('version')!r} does not match pinned {ARCHLAB_VERSION}"
            )
        if self.hardware_id not in {"A4E", "A4S"}:
            raise ValueError("the validated ArchLab adapter supports A4E and A4S only")
        if self.scheduler != "greedy":
            raise ValueError(f"unsupported ArchLab scheduler {self.scheduler!r}")
        if type(self.base_alignment_bytes) is not int or self.base_alignment_bytes <= 0:
            raise ValueError("ArchLab source alignment must be a positive integer")
