"""Orthophotos resampled to the model's ground resolution, cut into model-sized windows."""

import json
import math
from collections.abc import Generator, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio import CRS
from rasterio.enums import Resampling
from rasterio.io import DatasetReader
from rasterio.merge import merge
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds, transform_geom


@dataclass(frozen=True)
class Tiling:
    gsd: float
    window: int
    stride: int
    coarsest_gsd: float
    block: float
    block_overlap: float

    def __post_init__(self) -> None:
        if not 0 < self.stride <= self.window:
            raise ValueError(f"stride must be between 1 and the window ({self.window}), got {self.stride}")
        if not 0 < self.gsd <= self.coarsest_gsd:
            raise ValueError(f"gsd must be positive and at most coarsest_gsd ({self.coarsest_gsd}), got {self.gsd}")
        if not 0 < self.block_overlap < self.block:
            raise ValueError(f"block_overlap must be between 0 and the block ({self.block}), got {self.block_overlap}")


@dataclass(frozen=True)
class Image:
    pixels: np.ndarray
    transform: Affine
    crs: CRS


@contextmanager
def open_metric(path: str | Path) -> Generator[DatasetReader | WarpedVRT]:
    """Open a raster, warping longitude and latitude on the fly to Web Mercator, whose units are metres."""
    with rasterio.open(path) as raster:
        if raster.crs is None:
            raise ValueError(f"{path} has no CRS")
        if not raster.crs.is_geographic:
            yield raster
            return
        with WarpedVRT(raster, crs="EPSG:3857", resampling=Resampling.bilinear) as warped:
            yield warped


def check_raster(path: str | Path, raster: DatasetReader | WarpedVRT, tiling: Tiling) -> None:
    """Refuse rasters the model cannot read: fewer than 3 bands, not 8-bit, or coarser than the training data."""
    if raster.count < 3:
        raise ValueError(f"{path} has {raster.count} bands, the model needs RGB")
    if raster.dtypes[0] != "uint8":
        raise ValueError(f"{path} holds {raster.dtypes[0]} pixels, the model needs 8-bit RGB")
    ground_resolution = raster.res[0] * ground_scale(raster.crs, raster.bounds)
    if ground_resolution > tiling.coarsest_gsd:
        raise ValueError(
            f"{path} has {ground_resolution * 100:.1f} cm pixels, coarser than the "
            f"{tiling.coarsest_gsd * 100:.1f} cm the model was trained on"
        )


def read_image(paths: Sequence[str | Path], tiling: Tiling, bounds: Sequence[float] | None = None) -> Image:
    """Mosaic RGB GeoTIFFs at the model's resolution; `bounds` are in the CRS `open_metric` gives the rasters."""
    with ExitStack() as stack:
        sources = [stack.enter_context(open_metric(path)) for path in paths]
        crs = sources[0].crs
        for path, raster in zip(paths, sources, strict=True):
            check_raster(path, raster, tiling)
            if raster.crs != crs:
                raise ValueError(f"{path} uses {raster.crs}, the other rasters {crs}")
        resolution = tiling.gsd / ground_scale(crs, bounds or sources[0].bounds)
        pixels, affine = merge(
            sources, bounds=bounds, res=resolution, indexes=[1, 2, 3], resampling=Resampling.bilinear
        )
    return Image(pixels, affine, crs)


def ground_scale(crs: CRS, bounds: Sequence[float]) -> float:
    """Ground metres per CRS unit: Mercator projections stretch distances by 1 / cos(latitude)."""
    if crs.to_dict().get("proj") == "merc":
        _, (latitude,) = transform(crs, "EPSG:4326", [(bounds[0] + bounds[2]) / 2], [(bounds[1] + bounds[3]) / 2])
        return math.cos(math.radians(latitude))
    if crs.is_projected and crs.linear_units == "metre":
        return 1.0
    raise ValueError(f"Rasters must use a metric projected CRS, got {crs}")


def window_offsets(size: int, tiling: Tiling) -> list[int]:
    steps = math.ceil(max(size - tiling.window, 0) / tiling.stride)
    return [index * tiling.stride for index in range(steps + 1)]


def windows(image: Image, tiling: Tiling) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield `(row, column, pixels)` windows, zero-padded past the image edge."""
    _, height, width = image.pixels.shape
    side = tiling.window
    for row in window_offsets(height, tiling):
        for column in window_offsets(width, tiling):
            pixels = image.pixels[:, row : row + side, column : column + side]
            if pixels.shape[1:] != (side, side):
                padded = np.zeros((3, side, side), dtype=np.uint8)
                padded[:, : pixels.shape[1], : pixels.shape[2]] = pixels
                pixels = padded
            yield row, column, pixels


def polygon_rings(path: str | Path) -> list[np.ndarray]:
    """Outer rings of the polygons in a GeoJSON file (EPSG:4326); refuses other geometries."""
    features = json.loads(Path(path).read_text())["features"]
    rings = []
    for feature in features:
        geometry = feature["geometry"]
        if geometry is None or geometry["type"] != "Polygon":
            raise ValueError(f"{path} must hold polygons, got {geometry and geometry['type']}")
        rings.append(np.array(geometry["coordinates"][0], dtype=float))
    return rings


def label_boxes(rings: Sequence[np.ndarray], image: Image) -> np.ndarray:
    """Axis-aligned pixel boxes `(x1, y1, x2, y2)` around the label rings."""
    boxes = []
    for ring in rings:
        xs, ys = transform("EPSG:4326", image.crs, ring[:, 0], ring[:, 1])
        columns, rows = ~image.transform @ (np.array(xs), np.array(ys))
        boxes.append([columns.min(), rows.min(), columns.max(), rows.max()])
    return np.array(boxes, dtype=float).reshape(-1, 4)


def read_areas(
    imagery: Sequence[str | Path], labels: str | Path, areas: str | Path, tiling: Tiling
) -> list[tuple[Image, np.ndarray]]:
    """One `(image, pixel boxes)` pair per area polygon, read from the one orthophoto it overlaps."""
    footprints = {}
    for path in imagery:
        with open_metric(path) as raster:
            footprints[path] = (raster.crs, transform_bounds(raster.crs, "EPSG:4326", *raster.bounds))
    label_rings, area_rings, sources = polygon_rings(labels), polygon_rings(areas), []
    if not area_rings:
        raise ValueError(f"{areas} holds no areas")
    for ring in area_rings:
        west, south, east, north = *ring.min(axis=0), *ring.max(axis=0)
        overlapping = [
            path
            for path, (_, (left, bottom, right, top)) in footprints.items()
            if left < east and right > west and bottom < north and top > south
        ]
        if len(overlapping) != 1:
            raise ValueError(
                f"The area with bounds {(west, south, east, north)} overlaps {len(overlapping)} orthophotos, needs one"
            )
        [path] = overlapping
        crs = footprints[path][0]
        image = read_image([path], tiling, bounds=transform_bounds("EPSG:4326", crs, west, south, east, north))
        sources.append((image, label_boxes(label_rings, image)))
    return sources


def utm_crs(longitude: float, latitude: float) -> CRS:
    return CRS.from_epsg((32600 if latitude >= 0 else 32700) + int((longitude + 180) // 6) + 1)


def block_polygon(column: int, row: int, block: float, utm: CRS) -> dict[str, Any]:
    """The square block at grid `(column, row)` of side `block` metres, as a GeoJSON polygon in EPSG:4326."""
    left, bottom, right, top = column * block, row * block, (column + 1) * block, (row + 1) * block
    corners = [(left, bottom), (right, bottom), (right, top), (left, top), (left, bottom)]
    return transform_geom(utm, "EPSG:4326", {"type": "Polygon", "coordinates": [corners]})


def split_areas(
    labels: str | Path, block: float, shares: dict[str, float], seed: int
) -> dict[str, list[dict[str, Any]]]:
    """Assign square blocks of `block` metres that hold labels to splits, so each split covers its own ground.

    Returns GeoJSON area features (EPSG:4326) per split name; every split gets at least one block.
    """
    if not math.isclose(sum(shares.values()), 1.0):
        raise ValueError(f"Split shares must add up to 1, got {shares}")
    centres = np.array([ring[:-1].mean(axis=0) for ring in polygon_rings(labels)])
    if not len(centres):
        raise ValueError(f"{labels} holds no labels to split")
    utm = utm_crs(*centres.mean(axis=0))
    xs, ys = transform("EPSG:4326", utm, centres[:, 0], centres[:, 1])
    cells = sorted({(int(x // block), int(y // block)) for x, y in zip(xs, ys, strict=True)})
    if len(cells) < len(shares):
        raise ValueError(f"Labels fill {len(cells)} blocks of {block} m, fewer than the {len(shares)} splits")
    order = np.random.default_rng(seed).permutation(len(cells))
    counts = np.maximum(1, np.floor(np.array(list(shares.values())) * len(cells)).astype(int))
    counts[0] = len(cells) - counts[1:].sum()
    areas, start = {}, 0
    for name, count in zip(shares, counts, strict=True):
        areas[name] = [
            {"type": "Feature", "geometry": block_polygon(*cells[index], block, utm), "properties": {"split": name}}
            for index in order[start : start + count]
        ]
        start += count
    return areas
