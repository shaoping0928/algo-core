from pathlib import Path

from core._paths import ensure_core_paths
ensure_core_paths()
__path__ = [str(Path(__file__).resolve().parents[1] / "core" / "legacy" / "modules")]
