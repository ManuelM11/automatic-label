"""DatasetExporter adapter: one `_annotations.coco.json` with polygons, next to the images."""

from __future__ import annotations

import json
from pathlib import Path

from src.adapters.coco.constants import ANNOTATIONS_FILE
from src.adapters.filesystem.folder_exporter import FolderExporter
from src.adapters.filesystem.shapes import Shape


class CocoExporter(FolderExporter):
    def __init__(self, folder: Path, simplify: float, copy_images: bool,
                 description: str = "") -> None:
        super().__init__(folder, simplify, copy_images)
        self._description = description

    def open(self, classes: list[str]) -> None:
        super().open(classes)
        self._category_ids = {
            class_name: category_id for category_id, class_name in enumerate(classes, start=1)}
        self._images: list[dict] = []
        self._annotations: list[dict] = []

    def _writeImage(self, file_name: str, width: int, height: int, shapes: list[Shape]) -> None:
        image_id = len(self._images) + 1
        self._images.append({"id": image_id, "file_name": file_name, "width": width,
                             "height": height})
        for shape in shapes:
            self._annotations.append({
                "id": len(self._annotations) + 1, "image_id": image_id,
                "category_id": self._category_ids[shape.class_name],
                "segmentation": [shape.polygon], "area": shape.area, "iscrowd": 0,
                "bbox": shape.bounding_box,
            })

    def close(self) -> Path:
        categories = [{"id": category_id, "name": class_name, "supercategory": "none"}
                      for class_name, category_id in self._category_ids.items()]
        content = {"info": {"description": self._description}, "licenses": [],
                   "categories": categories, "images": self._images,
                   "annotations": self._annotations}
        path = self._folder / ANNOTATIONS_FILE
        path.write_text(json.dumps(content), encoding="utf-8")
        return path
