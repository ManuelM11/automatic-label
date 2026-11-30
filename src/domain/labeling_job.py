"""What one labeling run produces and where."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class LabelingJob:
    project: str  # folder under data/ and project name at the platform
    project_folder: Path  # data/<project>/
    project_type: str
    group: str  # annotation group of the project
    split: str  # train / valid / test
    limit: int | None  # None = every image
    source_label: str  # written to the manifest as the origin of the dataset
    settings: dict = field(default_factory=dict)  # configuration used, kept in the manifest
    upload_as: str | None = None  # existing project at the platform to upload to
    batch: str | None = None  # name of the upload batch at the platform
    needs_review: bool = False  # upload as pre-annotations that a person must approve
    next_step: str = ""  # hint printed at the end, e.g. how to upload the result
