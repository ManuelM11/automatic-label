"""Fixed project locations. Anything tunable lives in `configs/*.yaml`."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
ENV_FILE = ROOT / ".env"
