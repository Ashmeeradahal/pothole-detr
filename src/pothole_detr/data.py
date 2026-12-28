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
    """Model and coarsest accepted resolution (m per pixel), window and step (pixels), read block and overlap (m)."""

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


def read_image(paths: Sequence[str | Path], tiling: Tiling, bounds: Sequence[float] | None = None) -> Image:
    """Mosaic RGB GeoTIFFs at the model's resolution; `bounds` are in the CRS `open_metric` gives the rasters."""
    with open_metric(paths[0]) as first:
        crs, extent, bands, dtype, native = (
            first.crs,
            bounds or first.bounds,
            first.count,
            first.dtypes[0],
            first.res[0],
        )
    if bands < 3:
        raise ValueError(f"{paths[0]} has {bands} bands, the model needs RGB")
    if dtype != "uint8":
        raise ValueError(f"{paths[0]} holds {dtype} pixels, the model needs 8-bit RGB")
    scale = ground_scale(crs, extent)
    if native * scale > tiling.coarsest_gsd:
        raise ValueError(
            f"{paths[0]} has {native * scale * 100:.1f} cm pixels, coarser than the "
            f"{tiling.coarsest_gsd * 100:.1f} cm the model was trained on"
        )
    resolution = tiling.gsd / scale
    with ExitStack() as stack:
        sources = [stack.enter_context(open_metric(path)) for path in paths]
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


def label_boxes(labels: str | Path, image: Image) -> np.ndarray:
    """Axis-aligned pixel boxes `(x1, y1, x2, y2)` around the GeoJSON polygons (EPSG:4326)."""
    boxes = []
    for feature in json.loads(Path(labels).read_text())["features"]:
        if feature["geometry"]["type"] != "Polygon":
            raise ValueError(f"Labels must be polygons, got {feature['geometry']['type']}")
        ring = np.array(transform_geom("EPSG:4326", image.crs, feature["geometry"])["coordinates"][0])
        columns, rows = ~image.transform @ (ring[:, 0], ring[:, 1])
        boxes.append([columns.min(), rows.min(), columns.max(), rows.max()])
    return np.array(boxes, dtype=float).reshape(-1, 4)


def read_areas(
    imagery: Sequence[str | Path], labels: str | Path, areas: str | Path, tiling: Tiling
) -> list[tuple[Image, np.ndarray]]:
    """One `(image, pixel boxes)` pair per area polygon (GeoJSON, EPSG:4326), read from the orthophoto covering it."""
    footprints = {}
    for path in imagery:
        with open_metric(path) as raster:
            footprints[path] = (raster.crs, transform_bounds(raster.crs, "EPSG:4326", *raster.bounds))
    sources = []
    for feature in json.loads(Path(areas).read_text())["features"]:
        ring = np.array(feature["geometry"]["coordinates"][0])
        west, south, east, north = *ring.min(axis=0), *ring.max(axis=0)
        covering = [
            path for path, (_, (w, s, e, n)) in footprints.items() if w < east and e > west and s < north and n > south
        ]
        if not covering:
            raise ValueError(f"No orthophoto covers the area {feature['geometry']}")
        crs = footprints[covering[0]][0]
        image = read_image([covering[0]], tiling, bounds=transform_bounds("EPSG:4326", crs, west, south, east, north))
        sources.append((image, label_boxes(labels, image)))
    return sources


def split_areas(
    labels: str | Path, block: float, shares: dict[str, float], seed: int
) -> dict[str, list[dict[str, Any]]]:
    """Assign square blocks of `block` metres that hold labels to splits, so each split covers its own ground.

    Returns GeoJSON area features (EPSG:4326) per split name; every split gets at least one block.
    """
    features = json.loads(Path(labels).read_text())["features"]
    centres = np.array([np.mean(feature["geometry"]["coordinates"][0][:-1], axis=0) for feature in features])
    longitude, latitude = centres.mean(axis=0)
    utm = CRS.from_epsg((32600 if latitude >= 0 else 32700) + int((longitude + 180) // 6) + 1)
    xs, ys = transform("EPSG:4326", utm, centres[:, 0], centres[:, 1])
    cells = sorted({(int(x // block), int(y // block)) for x, y in zip(xs, ys, strict=True)})
    if not math.isclose(sum(shares.values()), 1.0):
        raise ValueError(f"Split shares must add up to 1, got {shares}")
    if len(cells) < len(shares):
        raise ValueError(f"Labels fill {len(cells)} blocks of {block} m, fewer than the {len(shares)} splits")
    order = np.random.default_rng(seed).permutation(len(cells))
    counts = np.maximum(1, np.floor(np.array(list(shares.values())) * len(cells)).astype(int))
    counts[0] = len(cells) - counts[1:].sum()
    areas, start = {}, 0
    for name, count in zip(shares, counts, strict=True):
        areas[name] = []
        for index in order[start : start + count]:
            column, row = cells[index]
            ring = [(column + dx) * block for dx in (0, 1, 1, 0, 0)], [(row + dy) * block for dy in (0, 0, 1, 1, 0)]
            polygon = transform_geom(
                utm, "EPSG:4326", {"type": "Polygon", "coordinates": [list(zip(*ring, strict=True))]}
            )
            areas[name].append({"type": "Feature", "geometry": polygon, "properties": {"split": name}})
        start += count
    return areas
