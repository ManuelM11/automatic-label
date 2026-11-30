"""Contract: a model that finds the objects of the dataset classes in an image."""

from __future__ import annotations

from abc import ABC, abstractmethod

from PIL import Image

from src.domain.detection import Detection


class Segmenter(ABC):
    @property
    @abstractmethod
    def classes(self) -> list[str]:
        """Dataset classes this segmenter can produce."""

    @property
    @abstractmethod
    def passes_per_image(self) -> int:
        """How many model passes one `segment` call makes (e.g. one per phrase)."""

    @abstractmethod
    def segment(self, image: Image.Image) -> list[Detection]:
        """Every object found in the image (or tile), in the coordinates of that image."""
