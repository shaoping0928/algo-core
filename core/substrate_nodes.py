"""Compatibility entry point for the legacy substrate implementation."""
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core._paths import ensure_core_paths
ensure_core_paths()
from core.legacy import substrate_nodes as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
