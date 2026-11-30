"""Splits an image into overlapping tiles, so small pieces are seen with zoom."""

from __future__ import annotations

from dataclasses import dataclass

Zone = tuple[int, int, int, int]  # x0, y0, x1, y1 in image pixels


@dataclass(frozen=True)
class TilingSettings:
    grid: tuple[int, int] = (2, 2)  # columns, rows of zoomed tiles; (1, 1) = full image only
    overlap: float = 0.25  # between tiles, fraction of the side; larger than the biggest piece
    edge_margin: float = 0.004  # fraction of the longest side that counts as "at the edge\"


def _spans(count: int, length: int, overlap: float) -> list[tuple[int, int]]:
    """`count` equal segments covering `length`, each overlapping the next by `overlap`."""
    if count == 1:
        return [(0, length)]
    size = (1 + (count - 1) * overlap) / count
    step = size - overlap
    return [(round(index * step * length), min(length, round((index * step + size) * length)))
            for index in range(count)]


def tileZones(width: int, height: int, grid: tuple[int, int], overlap: float) -> list[Zone]:
    """The full image first, then the grid tiles (columns x rows) unless the grid is 1x1."""
    zones: list[Zone] = [(0, 0, width, height)]
    if tuple(grid) == (1, 1):
        return zones
    columns, rows = grid
    for y0, y1 in _spans(rows, height, overlap):
        for x0, x1 in _spans(columns, width, overlap):
            zones.append((x0, y0, x1, y1))
    return zones


def isCutByInnerEdge(box: tuple[int, int, int, int], zone: Zone, width: int, height: int,
                     margin: int) -> bool:
    """True when a box (in tile coordinates) touches a tile edge that is not an image edge:
    the piece is cut there and another zone sees it whole."""
    x0, y0, x1, y1 = zone
    return ((box[0] <= margin and x0 > 0) or (box[1] <= margin and y0 > 0)
            or (x1 - x0 - box[2] <= margin and x1 < width)
            or (y1 - y0 - box[3] <= margin and y1 < height))
