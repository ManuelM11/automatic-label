"""Configuration of the pre-annotation with SAM3: `configs/labeling.yaml`."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path

from src.config.base import YamlConfig, absolutePath
from src.domain.constants import EXPORT_FORMATS, SPLITS
from src.domain.detection_merger import MergeSettings
from src.domain.errors import AppError
from src.domain.tiling import TilingSettings


@dataclass(frozen=True)
class Sam3Config:
    model_id: str
    device: str
    confidence: float
    mask_threshold: float
    prompts: dict[str, list[str]]  # dataset class -> phrases


@dataclass(frozen=True)
class ExportConfig:
    output_format: str
    project: str
    upload_as: str | None
    batch: str
    needs_review: bool
    project_type: str
    group: str
    split: str
    limit: int | None
    simplify: float
    copy_images: bool


@dataclass(frozen=True)
class LabelingConfig(YamlConfig):
    FILE = "labeling.yaml"

    images: Path
    data: Path
    previews: Path
    sam3: Sam3Config
    tiling: TilingSettings
    merging: MergeSettings
    export: ExportConfig

    @classmethod
    def fromDict(cls, values: dict) -> LabelingConfig:
        """Unknown keys are an error (typos), like missing ones."""
        paths = {name: absolutePath(value) for name, value in values["paths"].items()}
        sam3 = dict(values["sam3"])
        sam3["prompts"] = {class_name: [phrases] if isinstance(phrases, str) else list(phrases)
                           for class_name, phrases in sam3["prompts"].items()}
        tiling = dict(values.get("tiling") or {})
        if "grid" in tiling:
            tiling["grid"] = tuple(tiling["grid"])
        export = dict(values["export"])
        export["output_format"] = export.pop("format")
        return cls(sam3=Sam3Config(**sam3), tiling=TilingSettings(**tiling),
                   merging=MergeSettings(**(values.get("merging") or {})),
                   export=ExportConfig(**export), **paths)._validated()

    def withOverrides(self, overrides: dict) -> LabelingConfig:
        """A copy where the given fields, of any section, replace the YAML values."""
        config = self
        for section_name in ("sam3", "tiling", "merging", "export"):
            section = getattr(config, section_name)
            names = {section_field.name for section_field in fields(section)}
            section_overrides = {name: overrides[name] for name in overrides if name in names}
            config = replace(config, **{section_name: replace(section, **section_overrides)})
        path_overrides = {name: overrides[name] for name in ("images", "data", "previews")
                          if name in overrides}
        return replace(config, **path_overrides)._validated()

    def _validated(self) -> LabelingConfig:
        if self.export.split not in SPLITS:
            raise AppError(f"export.split must be one of {', '.join(SPLITS)}")
        if self.export.output_format not in EXPORT_FORMATS:
            raise AppError(f"export.format must be one of {', '.join(EXPORT_FORMATS)}")
        return self
