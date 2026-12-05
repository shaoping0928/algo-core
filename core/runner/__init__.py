from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[1] / "legacy" / "runner")]
from core.legacy.runner import *
