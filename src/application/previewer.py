"""`preview`: one image, saved as original | segmentation, to tune the parameters by eye."""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image

from src.application.piece_detector import PieceDetector
from src.domain.detection import Detection
from src.domain.errors import AppError
from src.ports.image_source import ImageSource

PREVIEW_WIDTH = 1600


class Previewer:
    def __init__(self, image_source: ImageSource, detector: PieceDetector,
                 previews_folder: Path) -> None:
        self._image_source = image_source
        self._detector = detector
        self._previews_folder = previews_folder

    def run(self, image_path: Path | None = None, background: str = "image") -> Path:
        """Without `image_path`, the first image of the source is used."""
        image_path = image_path or self._image_source.listImages()[0]
        if not image_path.exists():
            raise AppError(f"image {image_path} does not exist")
        image = self._image_source.loadImage(image_path)
        result = self._detector.detect(image)

        preview_path = self._previews_folder / f"{image_path.stem}.jpg"
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        self._sideBySide(image, result.detections, background).save(preview_path, quality=92)
        print(f"{image_path.name}: {len(result.detections)} pieces | {result.stats}")
        print(f"  {preview_path}")
        return preview_path

    @staticmethod
    def _drawMasks(image: Image.Image, detections: list[Detection],
                   background: str) -> Image.Image:
        """Only the segmentations, one colour per piece, over the image or over black."""
        over_image = background == "image"
        canvas = image.copy() if over_image else Image.new("RGB", image.size, "black")
        opacity = int(0.6 * 255) if over_image else 255
        color_source = random.Random(0)
        for detection in detections:
            x0, y0, x1, y1 = detection.box
            color = tuple(color_source.randint(40, 255) for _ in range(3))
            layer = Image.new("RGB", (x1 - x0, y1 - y0), color)
            stencil = Image.fromarray((detection.mask * opacity).astype("uint8"))
            canvas.paste(layer, (x0, y0), stencil)
        return canvas

    def _sideBySide(self, image: Image.Image, detections: list[Detection],
                    background: str) -> Image.Image:
        segmentation = self._drawMasks(image, detections, background)
        width, height = image.size
        gap = max(4, width // 150)
        canvas = Image.new("RGB", (width * 2 + gap, height), "white")
        canvas.paste(image, (0, 0))
        canvas.paste(segmentation, (width + gap, 0))
        canvas.thumbnail((PREVIEW_WIDTH, PREVIEW_WIDTH))
        return canvas
