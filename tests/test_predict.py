import numpy as np
import pytest
import rasterio
from rasterio import CRS
from rasterio.transform import from_origin
from rasterio.warp import transform

from pothole_detr.config import load
from pothole_detr.data import Image
from pothole_detr.predict import blocks, detect, drop_overlaps, predict

TILING = load().tiling
WINDOW = TILING.window


class BrightSquareSession:
    """Stands in for the ONNX model: reports the bright square in a window when all of it is visible."""

    def run(self, _outputs, feeds):
        pixels = feeds["images"][0, 0]
        logits, boxes = np.full((1, 300, 1), -10.0), np.zeros((1, 300, 4))
        rows, columns = np.nonzero(pixels > 0.5)
        if (
            len(rows)
            and rows.min() > 0
            and columns.min() > 0
            and rows.max() < WINDOW - 1
            and columns.max() < WINDOW - 1
        ):
            x1, y1, x2, y2 = columns.min(), rows.min(), columns.max() + 1, rows.max() + 1
            logits[0, 0, 0] = 5.0
            boxes[0, 0] = [(x1 + x2) / 2 / WINDOW, (y1 + y2) / 2 / WINDOW, (x2 - x1) / WINDOW, (y2 - y1) / WINDOW]
        return logits.astype(np.float32), boxes.astype(np.float32)


def image_with_square(x1, y1, size=40, height=2500, width=2500):
    pixels = np.zeros((3, height, width), dtype=np.uint8)
    pixels[:, y1 : y1 + size, x1 : x1 + size] = 255
    return Image(pixels, from_origin(330000.0, 3063000.0, 0.02, 0.02), CRS.from_epsg(32645))


def test_square_in_the_overlap_of_four_windows_is_reported_once_at_its_place():
    boxes, scores = detect(
        BrightSquareSession(), image_with_square(850, 850), threshold=0.5, tiling=TILING, overlap_iou=None
    )
    np.testing.assert_allclose(boxes, [[850, 850, 890, 890]])
    assert scores[0] > 0.99


def test_square_near_the_far_edge_is_found_in_the_padded_last_window():
    boxes, _ = detect(
        BrightSquareSession(), image_with_square(2440, 2440), threshold=0.5, tiling=TILING, overlap_iou=None
    )
    np.testing.assert_allclose(boxes, [[2440, 2440, 2480, 2480]])


def test_threshold_drops_low_scores():
    boxes, scores = detect(
        BrightSquareSession(), image_with_square(850, 850), threshold=0.999, tiling=TILING, overlap_iou=None
    )
    assert len(boxes) == len(scores) == 0


def test_a_score_equal_to_the_threshold_is_kept():
    _, scores = detect(
        BrightSquareSession(), image_with_square(850, 850), threshold=0.5, tiling=TILING, overlap_iou=None
    )
    boxes, _ = detect(
        BrightSquareSession(), image_with_square(850, 850), threshold=float(scores[0]), tiling=TILING, overlap_iou=None
    )
    assert len(boxes) == 1


def test_predict_reads_blocks_and_reports_each_pothole_once(tmp_path):
    tiling = load(overrides=["tiling.block=30", "tiling.block_overlap=6"]).tiling
    pixels = np.zeros((3, 4000, 4000), dtype=np.uint8)
    # Blocks of 30 m (1500 px) step 24 m, so the overlaps run from 1200 to 1500 px and 2400 to 2700 px.
    corners = [(1280, 1280), (1300, 2480), (2480, 2480)]
    for x1, y1 in corners:
        pixels[:, y1 : y1 + 40, x1 : x1 + 40] = 255
    path = tmp_path / "orthophoto.tif"
    profile = {"driver": "GTiff", "width": 4000, "height": 4000, "count": 3, "dtype": "uint8", "crs": "EPSG:32645"}
    with rasterio.open(path, "w", transform=from_origin(330000.0, 3063000.0, 0.02, 0.02), **profile) as raster:
        raster.write(pixels)
    found = predict(BrightSquareSession(), [path], 0.5, tiling, None)["features"]
    with rasterio.open(path) as raster:
        expected = sorted(raster.xy(y1 + 20, x1 + 20) for x1, y1 in corners)
    centres = sorted(
        transform(
            "EPSG:4326",
            "EPSG:32645",
            *np.array(feature["geometry"]["coordinates"][0][:-1]).mean(axis=0, keepdims=True).T,
        )
        for feature in found
    )
    np.testing.assert_allclose(np.array(centres).reshape(-1, 2), expected, atol=0.05)


class CountingSession(BrightSquareSession):
    def __init__(self):
        self.calls = 0

    def run(self, _outputs, feeds):
        self.calls += 1
        return super().run(_outputs, feeds)


def test_detect_skips_windows_without_imagery():
    pixels = np.zeros((3, 2500, 2500), dtype=np.uint8)
    pixels[:, :, :1500] = 90
    image = Image(pixels, from_origin(330000.0, 3063000.0, 0.02, 0.02), CRS.from_epsg(32645))
    session = CountingSession()
    detect(session, image, threshold=0.5, tiling=TILING, overlap_iou=None)
    assert session.calls == 6


def test_blocks_of_a_raster_smaller_than_one_block_are_its_bounds(tmp_path):
    path = tmp_path / "chip.tif"
    pixels = np.full((3, 400, 400), 90, dtype=np.uint8)
    profile = {"driver": "GTiff", "width": 400, "height": 400, "count": 3, "dtype": "uint8", "crs": "EPSG:32645"}
    with rasterio.open(path, "w", transform=from_origin(330000.0, 3063000.0, 0.02, 0.02), **profile) as raster:
        raster.write(pixels)
    [(block, _)] = blocks([path], TILING)
    with rasterio.open(path) as raster:
        assert block == raster.bounds


def test_predict_on_a_longitude_latitude_raster_reports_the_pothole_in_place(tmp_path):
    path, step, (west, north) = tmp_path / "lonlat.tif", 3e-7, (85.27, 27.68)
    pixels = np.full((3, 1500, 1500), 90, dtype=np.uint8)
    pixels[:, 700:740, 700:740] = 255
    profile = {"driver": "GTiff", "width": 1500, "height": 1500, "count": 3, "dtype": "uint8", "crs": "EPSG:4326"}
    with rasterio.open(path, "w", transform=from_origin(west, north, step, step), **profile) as raster:
        raster.write(pixels)
    [feature] = predict(BrightSquareSession(), [path], 0.5, TILING, None)["features"]
    ring = np.array(feature["geometry"]["coordinates"][0][:-1])
    np.testing.assert_allclose(ring.mean(axis=0), [west + 720 * step, north - 720 * step], atol=3 * step)


def test_blocks_refuse_rasters_in_different_crs(tmp_path):
    profile = {"driver": "GTiff", "width": 8, "height": 8, "count": 3, "dtype": "uint8"}
    paths = []
    for name, crs, origin in [("utm45", "EPSG:32645", 330000.0), ("utm44", "EPSG:32644", 800000.0)]:
        paths.append(tmp_path / f"{name}.tif")
        with rasterio.open(paths[-1], "w", crs=crs, transform=from_origin(origin, 3063000.0, 0.04, 0.04), **profile):
            pass
    with pytest.raises(ValueError, match="uses EPSG:32644"):
        list(blocks(paths, TILING))


def test_drop_overlaps_keeps_the_higher_scoring_of_two_near_copies_and_a_small_box_inside_a_big_one():
    boxes = np.array([[0, 0, 100, 100], [1, 1, 101, 101], [10, 10, 30, 30], [200, 200, 240, 240]], dtype=float)
    scores = np.array([0.5, 0.6, 0.4, 0.3])
    assert drop_overlaps(boxes, scores, 0.5).tolist() == [1, 2, 3]


def test_drop_overlaps_keeps_a_pair_overlapping_exactly_at_the_cut_off():
    boxes = np.array([[0, 0, 100, 100], [0, 0, 100, 50]], dtype=float)
    assert drop_overlaps(boxes, np.array([0.9, 0.8]), 0.5).tolist() == [0, 1]
    assert drop_overlaps(boxes, np.array([0.9, 0.8]), 0.49).tolist() == [0]


def test_drop_overlaps_matches_torchvision_nms():
    torch = pytest.importorskip("torch")
    from torchvision.ops import nms

    generator = np.random.default_rng(0)
    corners = generator.uniform(0, 900, (300, 2))
    boxes = np.hstack([corners, corners + generator.uniform(10, 120, (300, 2))])
    boxes[:5, 2:] = boxes[:5, :2]
    scores = generator.permutation(300) / 300
    for overlap_iou in [0.3, 0.5, 0.7]:
        expected = nms(torch.from_numpy(boxes), torch.from_numpy(scores), overlap_iou).tolist()
        assert drop_overlaps(boxes, scores, overlap_iou).tolist() == expected


class TwoCopiesSession(BrightSquareSession):
    """Reports the bright square twice, as two near-identical queries with different scores."""

    def run(self, _outputs, feeds):
        logits, boxes = super().run(_outputs, feeds)
        logits[0, 1, 0], boxes[0, 1] = 4.0, boxes[0, 0] + [0.0005, 0.0, 0.0, 0.0]
        return logits, boxes


def test_detect_reports_near_copies_once_when_overlaps_are_dropped():
    image = image_with_square(850, 850)
    kept, kept_scores = detect(TwoCopiesSession(), image, threshold=0.5, tiling=TILING, overlap_iou=0.5)
    both, _ = detect(TwoCopiesSession(), image, threshold=0.5, tiling=TILING, overlap_iou=None)
    assert (len(kept), len(both)) == (1, 2)
    assert kept_scores[0] == pytest.approx(1 / (1 + np.exp(-5.0)))
