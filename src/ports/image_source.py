"""Contract: where the images to label come from."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from PIL import Image


class ImageSource(ABC):
    @property
    @abstractmethod
    def location(self) -> Path:
        """Local folder where the images are (or get downloaded to)."""

    @abstractmethod
    def listImages(self) -> list[Path]:
        """Paths of the images to label, in a stable order."""

    @abstractmethod
    def loadImage(self, path: Path) -> Image.Image:
        """The image as RGB, oriented the way viewers show it."""
