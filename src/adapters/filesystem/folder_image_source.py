"""ImageSource adapter: the images are the files under a local folder, subfolders included."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

from src.domain.errors import AppError
from src.ports.image_source import ImageSource

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


class FolderImageSource(ImageSource):
    def __init__(self, folder: Path) -> None:
        self._folder = folder

    @property
    def location(self) -> Path:
        return self._folder

    def listImages(self) -> list[Path]:
        if not self._folder.is_dir():
            raise AppError(f"images folder {self._folder} does not exist (paths.images)")
        image_paths = sorted(path for path in self._folder.rglob("*")
                             if path.suffix.lower() in IMAGE_EXTENSIONS)
        if not image_paths:
            raise AppError(f"no images found in {self._folder}")
        return image_paths

    def loadImage(self, path: Path) -> Image.Image:
        # Rotated as EXIF says, so coordinates match what viewers and Roboflow show.
        return ImageOps.exif_transpose(Image.open(path)).convert("RGB")
