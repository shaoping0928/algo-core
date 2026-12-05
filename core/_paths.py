"""Path bootstrap for consolidated legacy modules and old flat imports."""
from __future__ import annotations

from pathlib import Path
import sys

CORE_ROOT = Path(__file__).resolve().parent
LEGACY_ROOT = CORE_ROOT / "legacy"
LEGACY_SUBPACKAGES = (
    "env", "memory", "stage", "planning", "runner", "compute", "modules",
)
SUBPACKAGES = tuple(
    str(Path("legacy") / name) for name in LEGACY_SUBPACKAGES
) + ("legacy", "arch")


def _search_paths():
    return (
        CORE_ROOT,
        *(LEGACY_ROOT / name for name in LEGACY_SUBPACKAGES),
        LEGACY_ROOT,
    )


def ensure_core_paths() -> None:
    """Register legacy implementation paths for historical flat imports."""
    for target in _search_paths():
        path_str = str(target)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def find_core_file(filename: str) -> Path:
    """Find a module by its migration-era flat filename."""
    for target in _search_paths():
        candidate = target / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{filename} not found under {CORE_ROOT}")
