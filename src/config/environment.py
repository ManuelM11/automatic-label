"""Loads `.env` into the environment. Secrets live there, never in arguments or YAML."""

from __future__ import annotations

import os
from pathlib import Path

from src.config.settings import ENV_FILE


class Environment:
    @staticmethod
    def load(path: Path = ENV_FILE) -> None:
        """Reads KEY=value lines without overriding what is already defined. Empty values,
        blank lines and `#` comments are skipped. Values are never printed."""
        if not path.exists():
            return
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            if value.strip():
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))
