"""Turns a detection mask into the polygon the exporters write."""

from __future__ import annotations

from dataclasses import dataclass

import cv2

from src.domain.detection import Detection


@dataclass(frozen=True)
class Shape:
    class_name: str
    polygon: list[float]  # flat [x1, y1, x2, y2, ...] in image pixels
    area: float  # area enclosed by the polygon

    @property
    def bounding_box(self) -> list[float]:
        """Box around the polygon as [x, y, width, height]."""
        x_values, y_values = self.polygon[0::2], self.polygon[1::2]
        return [min(x_values), min(y_values), max(x_values) - min(x_values),
                max(y_values) - min(y_values)]


def detectionToShape(detection: Detection, simplify: float) -> Shape | None:
    """Largest contour of the mask as a polygon; None when no usable contour is left.
    `simplify` is a fraction of the perimeter: higher gives fewer points."""
    contours, _ = cv2.findContours(detection.mask.astype("uint8"), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    contour = cv2.approxPolyDP(contour, simplify * cv2.arcLength(contour, True), True)
    if len(contour) < 3:
        return None
    offset_x, offset_y = detection.box[0], detection.box[1]
    polygon = [float(value) for point_x, point_y in contour.reshape(-1, 2)
               for value in (point_x + offset_x, point_y + offset_y)]
    return Shape(detection.class_name, polygon, float(cv2.contourArea(contour)))
