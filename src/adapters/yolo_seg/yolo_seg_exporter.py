"""DatasetExporter adapter: YOLO segmentation layout (`images/`, `labels/`, `data.yaml`)."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.adapters.filesystem.folder_exporter import FolderExporter
from src.adapters.filesystem.shapes import Shape

DATA_FILE = "data.yaml"


class YoloSegExporter(FolderExporter):
    def open(self, classes: list[str]) -> None:
        super().open(classes)
        self._labelFolder().mkdir(parents=True)
        self._class_indexes = {class_name: index for index, class_name in enumerate(classes)}

    def _imageFolder(self) -> Path:
        return self._folder / "images"

    def _labelFolder(self) -> Path:
        return self._folder / "labels"

    def _writeImage(self, file_name: str, width: int, height: int, shapes: list[Shape]) -> None:
        """One line per piece: class index, then x y pairs normalized to 0..1."""
        lines = []
        for shape in shapes:
            coordinates = [f"{value / (width if position % 2 == 0 else height):.6f}"
                           for position, value in enumerate(shape.polygon)]
            lines.append(" ".join([str(self._class_indexes[shape.class_name]), *coordinates]))
        label_path = self._labelFolder() / f"{Path(file_name).stem}.txt"
        label_path.write_text("\n".join(lines), encoding="utf-8")

    def close(self) -> Path:
        names = {index: class_name for class_name, index in self._class_indexes.items()}
        content = {"path": ".", "train": "images", "val": "images", "names": names}
        path = self._folder / DATA_FILE
        path.write_text(yaml.safe_dump(content, sort_keys=False, allow_unicode=True),
                        encoding="utf-8")
        return path
