"""Contract: writes the generated labels as a dataset in some format (COCO, YOLO-seg...)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.domain.detection import Detection
from src.domain.manifest import SplitSummary


class DatasetExporter(ABC):
    @abstractmethod
    def open(self, classes: list[str]) -> None:
        """Creates the output folder and gets ready to receive images."""

    @abstractmethod
    def addImage(self, source: Path, width: int, height: int,
                 detections: list[Detection]) -> int:
        """Adds one image with its detections; returns how many annotations were written.
        An image that ends with no annotations is left out of the dataset."""

    @abstractmethod
    def close(self) -> Path:
        """Finishes writing and returns the path to show the user."""

    @abstractmethod
    def summary(self) -> SplitSummary:
        """Images, annotations and count per class written so far."""
