"""DCASE Task 2 file handling: find clips and parse labels from file names.

File names look like ``section_00_source_test_anomaly_0012_<attributes>.wav``. A "site" in this project
is (machine type, section, domain).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

PATTERN = re.compile(r"section_(\d+)_(source|target)_(train|test)_(normal|anomaly)_(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class Clip:
    path: Path
    machine: str
    section: str
    domain: str      # "source" | "target"
    split: str       # "train" | "test"
    anomaly: int     # 0 normal, 1 anomalous

    @property
    def site(self) -> tuple[str, str, str]:
        return (self.machine, self.section, self.domain)


def parse_clip(path: Path, machine: str) -> Clip | None:
    """``None`` for files that are not train/test clips (e.g. supplementary clean/noise data)."""
    m = PATTERN.search(path.name)
    if not m:
        return None
    section, domain, split, label, _ = m.groups()
    return Clip(path, machine, section, domain.lower(), split.lower(), int(label.lower() == "anomaly"))


def list_clips(raw_dir: Path, machine: str) -> list[Clip]:
    """All train/test clips of one machine type under ``raw_dir/<machine>``, sorted by path."""
    clips = [c for p in sorted((raw_dir / machine).rglob("*.wav")) if (c := parse_clip(p, machine))]
    if not clips:
        raise FileNotFoundError(f"no DCASE clips found under {raw_dir / machine}")
    return clips
