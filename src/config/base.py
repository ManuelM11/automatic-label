"""Base for the configurations read from `configs/*.yaml`."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.config.settings import CONFIGS, ROOT
from src.domain.errors import AppError


def absolutePath(value: str) -> Path:
    """Relative paths in the YAML files start at the project root."""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


class YamlConfig:
    """Each subclass declares its `FILE` and how to build itself in `fromDict`."""

    FILE: str

    @classmethod
    def fromDict(cls, values: dict):
        raise NotImplementedError

    @classmethod
    def _defaultPath(cls) -> Path:
        """`configs/<name>.local.yaml` (not committed) wins over `configs/<name>.yaml`."""
        local_path = CONFIGS / cls.FILE.replace(".yaml", ".local.yaml")
        return local_path if local_path.exists() else CONFIGS / cls.FILE

    @classmethod
    def load(cls, path: Path | None = None):
        """Reads the default YAML of the class, or another file when `path` is given."""
        path = path or cls._defaultPath()
        if not path.exists():
            raise AppError(f"missing config file {path}")
        values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        try:
            return cls.fromDict(values)
        except (KeyError, TypeError) as error:
            raise AppError(f"{path}: missing or unexpected key ({error})") from error
