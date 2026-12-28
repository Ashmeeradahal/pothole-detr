import json
import math

import numpy as np
import pytest
import rasterio
import rasterio.warp
from rasterio.transform import from_origin

from pothole_detr.config import load
from pothole_detr.data import (
    Image,
    label_boxes,
    polygon_rings,
    read_areas,
    read_image,
    split_areas,
    window_offsets,
)
from pothole_detr.predict import to_geojson

TILING = load().tiling


def write_raster(path, crs, resolution, origin=(330000.0, 3063000.0), size=64, bands=3, value=100, dtype="uint8"):
    profile = {
        "driver": "GTiff",
        "width": size,
        "height": size,
        "count": bands,
        "dtype": dtype,
        "crs": crs,
        "transform": from_origin(*origin, resolution, resolution),
    }
    with rasterio.open(path, "w", **profile) as raster:
        raster.write(np.full((bands, size, size), value, dtype=dtype))
    return path


@pytest.mark.parametrize("size", [500, TILING.window, TILING.window + 1, 3000])
def test_window_offsets_cover_the_whole_image(size):
    offsets = window_offsets(size, TILING)
    assert offsets[0] == 0
    assert offsets[-1] + TILING.window >= size
    assert np.all(np.diff(offsets) == TILING.stride)
    assert len(offsets) == 1 or offsets[-2] + TILING.window < size


def test_read_image_resamples_metric_raster_to_model_gsd(tmp_path):
    image = read_image([write_raster(tmp_path / "utm.tif", "EPSG:32645", 0.04)], TILING)
    assert image.transform.a == pytest.approx(TILING.gsd)
    assert image.pixels.shape == (3, 128, 128)


@pytest.mark.parametrize("crs", ["EPSG:3857", "ESRI:102100"])
def test_read_image_corrects_mercator_for_latitude(tmp_path, crs):
    latitude = 27.68
    y = 6378137.0 * math.log(math.tan(math.pi / 4 + math.radians(latitude) / 2))
    image = read_image([write_raster(tmp_path / "mercator.tif", crs, 0.04, origin=(9492000.0, y))], TILING)
    assert image.transform.a == pytest.approx(TILING.gsd / math.cos(math.radians(latitude)), rel=1e-4)


def test_read_image_warps_longitude_latitude_rasters_to_web_mercator(tmp_path):
    latitude = 27.68
    image = read_image([write_raster(tmp_path / "lonlat.tif", "EPSG:4326", 3e-7, origin=(85.27, latitude))], TILING)
    assert image.crs == rasterio.CRS.from_epsg(3857)
    assert image.transform.a == pytest.approx(TILING.gsd / math.cos(math.radians(latitude)), rel=1e-3)
    assert image.pixels[:, 2:-2, 2:-2].min() == 100


def test_read_image_rejects_rasters_in_feet(tmp_path):
    with pytest.raises(ValueError, match="metric projected CRS"):
        read_image([write_raster(tmp_path / "feet.tif", "EPSG:2227", 0.1, origin=(6000000.0, 2100000.0))], TILING)


def test_read_image_rejects_single_band_rasters(tmp_path):
    with pytest.raises(ValueError, match="needs RGB"):
        read_image([write_raster(tmp_path / "grey.tif", "EPSG:32645", 0.04, bands=1)], TILING)


def test_pixel_boxes_survive_a_round_trip_through_geojson(tmp_path):
    image = Image(
        np.zeros((3, 2000, 2000), dtype=np.uint8),
        from_origin(330000.0, 3063000.0, 0.02, 0.02),
        rasterio.CRS.from_epsg(32645),
    )
    boxes = np.array([[10.0, 20.0, 60.0, 90.0], [1500.5, 700.25, 1580.0, 760.0]])
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps(to_geojson(boxes, np.array([0.9, 0.5]), image)))
    np.testing.assert_allclose(label_boxes(polygon_rings(labels), image), boxes, atol=1e-3)


def test_read_image_rejects_rasters_that_are_not_8_bit(tmp_path):
    path = write_raster(tmp_path / "wide.tif", "EPSG:32645", 0.04, size=8, value=300, dtype="uint16")
    with pytest.raises(ValueError, match="8-bit"):
        read_image([path], TILING)


def label_file(path, points):
    def square(lon, lat, size=0.00002):
        ring = [[lon, lat], [lon + size, lat], [lon + size, lat + size], [lon, lat + size], [lon, lat]]
        return {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}

    path.write_text(json.dumps({"type": "FeatureCollection", "features": [square(*point) for point in points]}))
    return path


def test_split_areas_gives_every_split_its_own_blocks(tmp_path):
    points = [(85.27 + 0.002 * index, 27.68) for index in range(10)]
    areas = split_areas(
        label_file(tmp_path / "labels.geojson", points), 100.0, {"train": 0.6, "val": 0.2, "test": 0.2}, 0
    )
    rings = {name: {json.dumps(feature["geometry"]) for feature in features} for name, features in areas.items()}
    assert [len(rings[name]) for name in ["train", "val", "test"]] == [6, 2, 2]
    assert not (rings["train"] & rings["val"] or rings["train"] & rings["test"] or rings["val"] & rings["test"])


def test_split_areas_refuses_fewer_blocks_than_splits(tmp_path):
    labels = label_file(tmp_path / "labels.geojson", [(85.27, 27.68), (85.27001, 27.68001)])
    with pytest.raises(ValueError, match="fewer than the 3 splits"):
        split_areas(labels, 100.0, {"train": 0.6, "val": 0.2, "test": 0.2}, 0)


def test_read_areas_reads_each_area_from_the_orthophoto_covering_it(tmp_path):
    west = write_raster(tmp_path / "west.tif", "EPSG:32645", 0.04, origin=(330000.0, 3063000.0), value=50, size=200)
    east = write_raster(tmp_path / "east.tif", "EPSG:32645", 0.04, origin=(331000.0, 3063000.0), value=200, size=200)
    lon, lat = rasterio.warp.transform("EPSG:32645", "EPSG:4326", [331001.0], [3062999.0])
    areas = label_file(tmp_path / "areas.geojson", [(lon[0], lat[0] - 0.00002)])
    [(image, boxes)] = read_areas([west, east], label_file(tmp_path / "labels.geojson", []), areas, TILING)
    assert image.transform.c == pytest.approx(331001.0, abs=1.0)
    assert 200 in image.pixels and 50 not in image.pixels
    assert boxes.shape == (0, 4)
    far = label_file(tmp_path / "far.geojson", [(86.5, 27.0)])
    with pytest.raises(ValueError, match="overlaps 0 orthophotos"):
        read_areas([west, east], label_file(tmp_path / "labels.geojson", []), far, TILING)


def test_read_image_refuses_imagery_coarser_than_the_training_data(tmp_path):
    with pytest.raises(ValueError, match="coarser than"):
        read_image([write_raster(tmp_path / "coarse.tif", "EPSG:32645", TILING.coarsest_gsd * 1.1)], TILING)


def test_coarsest_check_measures_mercator_pixels_on_the_ground(tmp_path):
    latitude = 27.68
    y = 6378137.0 * math.log(math.tan(math.pi / 4 + math.radians(latitude) / 2))
    read_image([write_raster(tmp_path / "mercator.tif", "EPSG:3857", 0.06, origin=(9492000.0, y))], TILING)
    with pytest.raises(ValueError, match="coarser than"):
        read_image([write_raster(tmp_path / "utm.tif", "EPSG:32645", 0.06)], TILING)


def test_read_areas_refuses_an_area_that_overlaps_two_orthophotos(tmp_path):
    west = write_raster(tmp_path / "west.tif", "EPSG:32645", 0.04, origin=(330000.0, 3063000.0), value=50, size=200)
    east = write_raster(tmp_path / "east.tif", "EPSG:32645", 0.04, origin=(330008.0, 3063000.0), value=200, size=200)
    lon, lat = rasterio.warp.transform("EPSG:32645", "EPSG:4326", [330007.0], [3062999.0])
    spanning = label_file(tmp_path / "spanning.geojson", [(lon[0], lat[0] - 0.00002)])
    with pytest.raises(ValueError, match="overlaps 2 orthophotos"):
        read_areas([west, east], label_file(tmp_path / "labels.geojson", []), spanning, TILING)


def test_areas_must_be_polygons(tmp_path):
    point = {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [85.27, 27.68]}}
    path = tmp_path / "points.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [point]}))
    with pytest.raises(ValueError, match="must hold polygons"):
        polygon_rings(path)


def test_split_areas_refuses_shares_that_do_not_add_up_to_one(tmp_path):
    labels = label_file(tmp_path / "labels.geojson", [(85.27 + 0.002 * index, 27.68) for index in range(10)])
    with pytest.raises(ValueError, match="add up to 1"):
        split_areas(labels, 100.0, {"train": 0.6, "val": 0.2, "test": 0.3}, 0)


def test_read_image_refuses_rasters_in_different_crs(tmp_path):
    utm45 = write_raster(tmp_path / "utm45.tif", "EPSG:32645", 0.04)
    utm44 = write_raster(tmp_path / "utm44.tif", "EPSG:32644", 0.04, origin=(800000.0, 3063000.0))
    with pytest.raises(ValueError, match="uses EPSG:32644"):
        read_image([utm45, utm44], TILING)


def test_read_areas_refuses_an_empty_areas_file(tmp_path):
    raster = write_raster(tmp_path / "ortho.tif", "EPSG:32645", 0.04)
    empty = label_file(tmp_path / "areas.geojson", [])
    with pytest.raises(ValueError, match="holds no areas"):
        read_areas([raster], label_file(tmp_path / "labels.geojson", []), empty, TILING)


def test_split_areas_refuses_an_empty_labels_file(tmp_path):
    with pytest.raises(ValueError, match="holds no labels"):
        split_areas(label_file(tmp_path / "labels.geojson", []), 100.0, {"train": 0.6, "val": 0.2, "test": 0.2}, 0)
