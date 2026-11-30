"""One object found by a segmentation model in an image."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Detection:
    """The mask is stored cropped to its box: full-size masks of ~100 pieces do not fit."""

    class_name: str
    score: float
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in image pixels; x1 and y1 exclusive
    mask: np.ndarray  # boolean, (y1 - y0) x (x1 - x0)
    area: int  # pixels of the mask

    @classmethod
    def fromFullMask(cls, class_name: str, score: float,
                     full_mask: np.ndarray) -> Detection | None:
        """Crops a mask the size of the image to its box; None when the mask is empty."""
        rows, columns = np.where(full_mask)
        if len(columns) == 0:
            return None
        box = (int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1)
        cropped_mask = full_mask[box[1]:box[3], box[0]:box[2]].copy()
        return cls(class_name, score, box, cropped_mask, len(columns))

    def shifted(self, offset_x: int, offset_y: int) -> Detection:
        """The same detection moved, e.g. from tile coordinates to image coordinates."""
        x0, y0, x1, y1 = self.box
        return replace(self, box=(x0 + offset_x, y0 + offset_y, x1 + offset_x, y1 + offset_y))

    def commonPixels(self, other: Detection) -> int:
        """Pixels the two masks share."""
        x0, y0 = max(self.box[0], other.box[0]), max(self.box[1], other.box[1])
        x1, y1 = min(self.box[2], other.box[2]), min(self.box[3], other.box[3])
        if x0 >= x1 or y0 >= y1:
            return 0
        own_part = self.mask[y0 - self.box[1]:y1 - self.box[1], x0 - self.box[0]:x1 - self.box[0]]
        other_part = other.mask[y0 - other.box[1]:y1 - other.box[1],
                                x0 - other.box[0]:x1 - other.box[0]]
        return int((own_part & other_part).sum())

    def iou(self, other: Detection) -> float:
        """Intersection over union of the two masks."""
        common = self.commonPixels(other)
        return common / (self.area + other.area - common) if common else 0.0
