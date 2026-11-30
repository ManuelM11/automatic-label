"""What every exporter that writes a dataset to a local folder has in common."""

from __future__ import annotations

import shutil
from abc import abstractmethod
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from src.adapters.filesystem.shapes import Shape, detectionToShape
from src.domain.detection import Detection
from src.domain.manifest import SplitSummary
from src.ports.dataset_exporter import DatasetExporter

EXIF_ORIENTATION = 274


class FolderExporter(DatasetExporter):
    """Handles the folder, image copies and counts; subclasses only write their format."""

    def __init__(self, folder: Path, simplify: float, copy_images: bool) -> None:
        self._folder = folder
        self._simplify = simplify
        self._copy_images = copy_images
        self._classes: list[str] = []
        self._per_class: Counter = Counter()
        self._image_count = 0

    def open(self, classes: list[str]) -> None:
        self._imageFolder().mkdir(parents=True)
        self._classes = list(classes)

    def addImage(self, source: Path, width: int, height: int,
                 detections: list[Detection]) -> int:
        shapes = [shape for detection in detections
                  if (shape := detectionToShape(detection, self._simplify)) is not None]
        if not shapes:
            return 0
        if self._copy_images:
            self._copyImage(source)
        self._writeImage(source.name, width, height, shapes)
        self._per_class.update(shape.class_name for shape in shapes)
        self._image_count += 1
        return len(shapes)

    def summary(self) -> SplitSummary:
        return SplitSummary(self._image_count, sum(self._per_class.values()),
                            dict(self._per_class))

    def _copyImage(self, source: Path) -> None:
        """The image is stored as the model saw it: with the EXIF rotation already applied."""
        target = self._imageFolder() / source.name
        with Image.open(source) as image:
            if image.getexif().get(EXIF_ORIENTATION, 1) == 1:
                shutil.copy2(source, target)
            else:
                ImageOps.exif_transpose(image).convert("RGB").save(target, quality=95)

    def _imageFolder(self) -> Path:
        """Where the image copies go; formats with their own layout override it."""
        return self._folder

    @abstractmethod
    def _writeImage(self, file_name: str, width: int, height: int, shapes: list[Shape]) -> None:
        """Records one image and its shapes in the format of the subclass."""
