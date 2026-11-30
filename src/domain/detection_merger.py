"""Fuses the candidates of every pass (zones x phrases) into one detection per piece."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.domain.detection import Detection


@dataclass(frozen=True)
class MergeSettings:
    duplicate_iou: float = 0.5  # two masks above this IoU are the same piece
    # A "double" mask fused several pieces. It is one when it holds 2+ masks that are...
    double_max_size_ratio: float = 0.8  # ...smaller than this fraction of its area,
    double_min_containment: float = 0.8  # ...inside it by at least this fraction of theirs,
    double_max_mutual_overlap: float = 0.2  # ...apart from each other (overlap below this),
    double_min_coverage: float = 0.6  # ...and together cover this fraction of its area.


@dataclass
class DetectionResult:
    detections: list[Detection]
    stats: dict[str, int] = field(default_factory=dict)


class DetectionMerger:
    def __init__(self, settings: MergeSettings) -> None:
        self._settings = settings

    def merge(self, candidates: list[Detection], image_height: int, passes: int) -> DetectionResult:
        singles = [candidate for candidate in candidates
                   if not self._isDouble(candidate, candidates)]
        kept = self._dropDuplicates(singles)
        # Reading order: rows of 1/20 of the height, left to right.
        kept.sort(key=lambda detection: (round(detection.box[1] / (image_height / 20)),
                                         detection.box[0]))
        stats = {"passes": passes, "candidates": len(candidates),
                 "doubles_removed": len(candidates) - len(singles),
                 "duplicates": len(singles) - len(kept)}
        return DetectionResult(kept, stats)

    def _isDouble(self, candidate: Detection, candidates: list[Detection]) -> bool:
        settings = self._settings
        inside = sorted(
            (other for other in candidates
             if other is not candidate
             and other.area < settings.double_max_size_ratio * candidate.area
             and candidate.commonPixels(other) >= settings.double_min_containment * other.area),
            key=lambda other: -other.area)
        separate: list[Detection] = []
        for other in inside:
            if all(other.commonPixels(chosen)
                   < settings.double_max_mutual_overlap * min(other.area, chosen.area)
                   for chosen in separate):
                separate.append(other)
        covered_area = sum(chosen.area for chosen in separate)
        return (len(separate) >= 2
                and covered_area >= settings.double_min_coverage * candidate.area)

    def _dropDuplicates(self, detections: list[Detection]) -> list[Detection]:
        """The same piece seen in several passes: the highest score stays."""
        kept: list[Detection] = []
        for detection in sorted(detections, key=lambda detection: -detection.score):
            if not any(detection.iou(other) > self._settings.duplicate_iou for other in kept):
                kept.append(detection)
        return kept
