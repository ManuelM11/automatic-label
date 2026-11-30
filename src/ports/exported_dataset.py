"""Contract: an annotated dataset downloaded from a platform, readable image by image."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class ExportedDataset(ABC):
    @property
    @abstractmethod
    def folder(self) -> Path:
        """Where the exported image files are."""

    @property
    @abstractmethod
    def images(self) -> list[dict]:
        """One record per image, with at least `id` and `file_name`."""

    @property
    @abstractmethod
    def classes(self) -> list[str]:
        """Class names of the dataset."""

    @abstractmethod
    def originalName(self, image: dict) -> str | None:
        """Name the image had before the platform renamed it, when known."""

    @abstractmethod
    def annotationsOf(self, image_id: int) -> list[dict]:
        """Annotations that belong to one image."""

    @abstractmethod
    def className(self, annotation: dict) -> str:
        """Class name of one annotation."""

    @abstractmethod
    def saveSubset(self, folder: Path, images: list[dict], annotations: list[dict]) -> None:
        """Writes to `folder` the same dataset restricted to those images."""
