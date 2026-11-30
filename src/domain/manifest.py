"""Manifest of a download: `data/<project>/manifest.json`."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.domain.constants import MANIFEST_FILE, NO_SPLIT
from src.domain.errors import AppError


OPTIONAL_FIELDS = ("unannotated", "config", "upload_as", "batch")  # left out of the file when empty


def splitAtDest(split: str) -> str:
    """Annotated images with no split at the source are uploaded to train."""
    return "train" if split == NO_SPLIT else split


@dataclass
class SplitSummary:
    images: int
    annotations: int
    per_class: dict[str, int] = field(default_factory=dict)


@dataclass
class Manifest:
    source: str
    project_type: str
    group: str
    classes: list[str]
    splits: dict[str, SplitSummary] = field(default_factory=dict)
    unannotated: dict | None = None
    config: dict | None = None  # settings of the labeling run that generated the dataset
    upload_as: str | None = None  # existing project at the platform this dataset goes to
    batch: str | None = None  # name of the upload batch; None = one per split
    needs_review: bool = False  # annotations are pre-annotations a person must approve

    @classmethod
    def load(cls, folder: Path) -> Manifest:
        path = folder / MANIFEST_FILE
        if not path.exists():
            raise AppError(f"{path} not found: run `download {folder.name}` first")
        values = json.loads(path.read_text(encoding="utf-8"))
        splits = {split: SplitSummary(**summary) for split, summary in values["splits"].items()}
        return cls(values["source"], values["project_type"], values["group"], values["classes"],
                   splits, values.get("unannotated"), values.get("config"),
                   values.get("upload_as"), values.get("batch"),
                   values.get("needs_review", False))

    def save(self, folder: Path) -> None:
        values = {name: value for name, value in asdict(self).items()
                  if value is not None or name not in OPTIONAL_FIELDS}
        (folder / MANIFEST_FILE).write_text(
            json.dumps(values, indent=2, ensure_ascii=False), encoding="utf-8")

    def totalPerClass(self) -> Counter:
        total: Counter = Counter()
        for summary in self.splits.values():
            total.update(summary.per_class)
        return total

    def expectedAtDest(self) -> Counter:
        """Images per split as they should end up at the destination."""
        expected: Counter = Counter()
        for split, summary in self.splits.items():
            expected[splitAtDest(split)] += summary.images
        return expected

    def describe(self) -> str:
        lines = [f"  {split:10} {summary.images:>5} images {summary.annotations:>6} annotations"
                 for split, summary in self.splits.items()]
        counts = ", ".join(f"{class_name} {count}"
                           for class_name, count in sorted(self.totalPerClass().items()))
        return "\n".join([*lines, f"  per class: {counts}"])
