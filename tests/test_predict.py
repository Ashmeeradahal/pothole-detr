import numpy as np
import rasterio
from rasterio import CRS
from rasterio.transform import from_origin
from rasterio.warp import transform

from pothole_detr.config import load
from pothole_detr.data import Image
from pothole_detr.predict import detect, predict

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
    boxes, scores = detect(BrightSquareSession(), image_with_square(850, 850), threshold=0.5, tiling=TILING)
    np.testing.assert_allclose(boxes, [[850, 850, 890, 890]])
    assert scores[0] > 0.99


def test_square_near_the_far_edge_is_found_in_the_padded_last_window():
    boxes, _ = detect(BrightSquareSession(), image_with_square(2440, 2440), threshold=0.5, tiling=TILING)
    np.testing.assert_allclose(boxes, [[2440, 2440, 2480, 2480]])


def test_threshold_drops_low_scores():
    boxes, scores = detect(BrightSquareSession(), image_with_square(850, 850), threshold=0.999, tiling=TILING)
    assert len(boxes) == len(scores) == 0


def test_a_score_equal_to_the_threshold_is_kept():
    _, scores = detect(BrightSquareSession(), image_with_square(850, 850), threshold=0.5, tiling=TILING)
    boxes, _ = detect(BrightSquareSession(), image_with_square(850, 850), threshold=float(scores[0]), tiling=TILING)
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
    found = predict(BrightSquareSession(), [path], 0.5, tiling)["features"]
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
