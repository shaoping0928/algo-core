from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[1] / "legacy" / "memory")]
from core.legacy.memory import *
