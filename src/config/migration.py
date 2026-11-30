"""Migration configuration: `configs/migration.yaml`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.config.base import YamlConfig, absolutePath


@dataclass(frozen=True)
class UploadConfig:
    license: str
    workers: int
    retries: int


@dataclass(frozen=True)
class MigrationConfig(YamlConfig):
    FILE = "migration.yaml"

    data: Path
    upload: UploadConfig

    @classmethod
    def fromDict(cls, values: dict) -> MigrationConfig:
        return cls(data=absolutePath(values["paths"]["data"]),
                   upload=UploadConfig(**values["upload"]))
