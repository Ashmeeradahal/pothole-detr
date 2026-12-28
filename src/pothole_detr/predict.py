"""Pothole detection with the ONNX model; needs only numpy, rasterio and onnxruntime."""

import math
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from rasterio.coords import BoundingBox
from rasterio.warp import transform_geom

from pothole_detr.data import Image, Tiling, ground_scale, open_metric, read_image, windows


def decode(logits: np.ndarray, boxes: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Window pixel boxes `(x1, y1, x2, y2)` and scores from one window's raw output (normalised cxcywh boxes)."""
    centres, sizes = boxes[0, :, :2] * window, boxes[0, :, 2:] * window
    return np.hstack([centres - sizes / 2, centres + sizes / 2]), 1 / (1 + np.exp(-logits[0, :, 0]))


def detect(session: Any, image: Image, threshold: float, tiling: Tiling) -> tuple[np.ndarray, np.ndarray]:
    """Pixel boxes `(x1, y1, x2, y2)` and scores at or above `threshold`.

    Windows overlap; a box is kept only by the window whose central part holds its centre.
    """
    _, height, width = image.pixels.shape
    margin, stride = (tiling.window - tiling.stride) // 2, tiling.stride
    last_row, last_column = height - tiling.window, width - tiling.window
    found_boxes, found_scores = [np.empty((0, 4))], [np.empty(0, dtype=np.float32)]
    for row, column, pixels in windows(image, tiling):
        if not pixels.any():
            continue
        raw = session.run(None, {"images": pixels[None].astype(np.float32) / 255})
        boxes, scores = decode(*raw, tiling.window)
        x, y = (boxes[:, 0] + boxes[:, 2]) / 2 + column, (boxes[:, 1] + boxes[:, 3]) / 2 + row
        inside_x = (x >= (column + margin if column else 0)) & (
            x < (column + margin + stride if column < last_column else width)
        )
        inside_y = (y >= (row + margin if row else 0)) & (y < (row + margin + stride if row < last_row else height))
        keep = (scores >= threshold) & inside_x & inside_y
        found_boxes.append(boxes[keep] + [column, row, column, row])
        found_scores.append(scores[keep])
    return np.vstack(found_boxes), np.concatenate(found_scores)


def to_geojson(boxes: np.ndarray, scores: np.ndarray, image: Image) -> dict[str, Any]:
    features = []
    for (x1, y1, x2, y2), score in zip(boxes, scores, strict=True):
        ring = [image.transform @ corner for corner in [(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)]]
        geometry = transform_geom(image.crs, "EPSG:4326", {"type": "Polygon", "coordinates": [ring]})
        features.append(
            {"type": "Feature", "geometry": geometry, "properties": {"class": "pothole", "confidence": float(score)}}
        )
    return {"type": "FeatureCollection", "features": features}


def blocks(paths: Sequence[str | Path], tiling: Tiling) -> Iterator[tuple[BoundingBox, BoundingBox]]:
    """Overlapping `(block, core)` bounds covering the rasters, in the CRS `open_metric` gives; cores tile them."""
    with open_metric(paths[0]) as first:
        crs = first.crs
    extents = []
    for path in paths:
        with open_metric(path) as raster:
            if raster.crs != crs:
                raise ValueError(f"{path} uses {raster.crs}, the other rasters {crs}")
            extents.append(raster.bounds)
    west, south = min(e.left for e in extents), min(e.bottom for e in extents)
    east, north = max(e.right for e in extents), max(e.top for e in extents)
    scale = ground_scale(crs, (west, south, east, north))
    size, step = tiling.block / scale, (tiling.block - tiling.block_overlap) / scale
    margin = (size - step) / 2
    columns = 1 + math.ceil(max(east - west - size, 0) / step)
    rows = 1 + math.ceil(max(north - south - size, 0) / step)
    for row in range(rows):
        for column in range(columns):
            left, top = west + column * step, north - row * step
            block = BoundingBox(left, max(top - size, south), min(left + size, east), top)
            core = BoundingBox(
                -math.inf if column == 0 else left + margin,
                -math.inf if row == rows - 1 else top - margin - step,
                math.inf if column == columns - 1 else left + margin + step,
                math.inf if row == 0 else top - margin,
            )
            yield block, core


def predict(session: Any, paths: Sequence[str | Path], threshold: float, tiling: Tiling) -> dict[str, Any]:
    """Pothole boxes in EPSG:4326 for RGB GeoTIFFs of one area, read one block at a time."""
    features = []
    for block, core in blocks(paths, tiling):
        image = read_image(paths, tiling, bounds=block)
        boxes, scores = detect(session, image, threshold, tiling)
        x, y = image.transform @ ((boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2)
        keep = (x >= core.left) & (x < core.right) & (y > core.bottom) & (y <= core.top)
        features += to_geojson(boxes[keep], scores[keep], image)["features"]
    return {"type": "FeatureCollection", "features": features}
