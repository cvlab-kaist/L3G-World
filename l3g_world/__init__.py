"""L3G-World inference with bundled upstream runtime dependencies."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = Path(__file__).resolve().parent / "external"
for folder in reversed([EXTERNAL / "cosmos", EXTERNAL / "gaussian", EXTERNAL]):
    sys.path.insert(0, str(folder))
