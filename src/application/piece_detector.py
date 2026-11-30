"""Detects the pieces of an image: full image + zoomed tiles, fused into one result."""

from __future__ import annotations

from PIL import Image

from src.domain.detection import Detection
from src.domain.detection_merger import DetectionMerger, DetectionResult, MergeSettings
from src.domain.tiling import TilingSettings, isCutByInnerEdge, tileZones
from src.ports.segmenter import Segmenter


class PieceDetector:
    def __init__(self, segmenter: Segmenter, tiling: TilingSettings,
                 merging: MergeSettings) -> None:
        self._segmenter = segmenter
        self._tiling = tiling
        self._merger = DetectionMerger(merging)

    @property
    def classes(self) -> list[str]:
        return self._segmenter.classes

    def detect(self, image: Image.Image) -> DetectionResult:
        width, height = image.size
        zones = tileZones(width, height, self._tiling.grid, self._tiling.overlap)
        margin = max(2, round(self._tiling.edge_margin * max(width, height)))

        candidates: list[Detection] = []
        for zone in zones:
            for detection in self._segmenter.segment(image.crop(zone)):
                if isCutByInnerEdge(detection.box, zone, width, height, margin):
                    continue
                candidates.append(detection.shifted(zone[0], zone[1]))
        passes = len(zones) * self._segmenter.passes_per_image
        return self._merger.merge(candidates, height, passes)
