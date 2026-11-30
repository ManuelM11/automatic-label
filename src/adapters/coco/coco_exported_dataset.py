"""ExportedDataset adapter: a COCO export, as Roboflow delivers it."""

from __future__ import annotations

import json
from pathlib import Path

from src.adapters.coco.constants import ANNOTATIONS_FILE
from src.domain.errors import AppError
from src.ports.exported_dataset import ExportedDataset


class CocoExportedDataset(ExportedDataset):
    def __init__(self, content: dict, folder: Path) -> None:
        self._content = content
        self._folder = folder
        self._class_names = {category["id"]: category["name"]
                             for category in content["categories"]}
        self._per_image: dict[int, list] = {}
        for annotation in content["annotations"]:
            self._per_image.setdefault(annotation["image_id"], []).append(annotation)

    @classmethod
    def singleIn(cls, root: Path) -> CocoExportedDataset:
        """Loads the one annotations file that must exist under `root`."""
        annotation_files = list(root.rglob(ANNOTATIONS_FILE))
        if len(annotation_files) != 1:
            raise AppError(f"expected a single {ANNOTATIONS_FILE} in the export, "
                           f"found {len(annotation_files)}")
        content = json.loads(annotation_files[0].read_text(encoding="utf-8"))
        return cls(content, annotation_files[0].parent)

    @property
    def folder(self) -> Path:
        return self._folder

    @property
    def images(self) -> list[dict]:
        return self._content["images"]

    @property
    def classes(self) -> list[str]:
        return [category["name"] for category in self._content["categories"]]

    def originalName(self, image: dict) -> str | None:
        return (image.get("extra") or {}).get("name")

    def annotationsOf(self, image_id: int) -> list[dict]:
        return self._per_image.get(image_id, [])

    def className(self, annotation: dict) -> str:
        return self._class_names.get(annotation["category_id"], "?")

    def saveSubset(self, folder: Path, images: list[dict], annotations: list[dict]) -> None:
        subset = {**self._content, "images": images, "annotations": annotations}
        (folder / ANNOTATIONS_FILE).write_text(json.dumps(subset), encoding="utf-8")
