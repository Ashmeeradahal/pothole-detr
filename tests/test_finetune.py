import json
from pathlib import Path

import numpy as np
import pytest
from rasterio import CRS
from rasterio.transform import from_origin

pytest.importorskip("lightly_train")
torch = pytest.importorskip("torch")

from pothole_detr import finetune as finetune_module  # noqa: E402
from pothole_detr.config import load  # noqa: E402
from pothole_detr.data import Image  # noqa: E402
from pothole_detr.finetune import Scores, best_f2, score, write_coco  # noqa: E402

CONFIG = load()
WINDOW = CONFIG.tiling.window
MATCH_IOU = CONFIG.evaluation.match_iou


def test_best_f2_picks_the_threshold_that_weighs_recall_twice():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    matched = np.array([True, False, True, False, True])
    result = best_f2(scores, matched, labels=4, map25=0.0)
    assert result.threshold == 0.5
    assert result.recall == pytest.approx(0.75)
    assert result.precision == pytest.approx(0.6)
    assert result.f2 == pytest.approx(5 * 0.6 * 0.75 / (4 * 0.6 + 0.75))


def test_write_coco_keeps_negative_windows_and_drops_mostly_cut_boxes(tmp_path):
    pixels = np.full((3, WINDOW, WINDOW + 500), 90, dtype=np.uint8)
    pixels[:, :, WINDOW:] = 0
    image = Image(pixels, from_origin(330000.0, 3063000.0, 0.02, 0.02), CRS.from_epsg(32645))
    inside, mostly_cut = [100, 100, 200, 200], [WINDOW - 20, 300, WINDOW + 80, 400]
    path = write_coco(
        [(image, np.array([inside, mostly_cut], dtype=float))], tmp_path, CONFIG.tiling, CONFIG.evaluation.min_visible
    )
    coco = json.loads(path.read_text())
    assert [image["file_name"] for image in coco["images"]] == ["0_0_0.png"]
    assert [(annotation["id"], annotation["bbox"]) for annotation in coco["annotations"]] == [(1, [100, 100, 100, 100])]
    assert (tmp_path / "images" / "0_0_0.png").is_file()


def test_best_f2_at_a_given_threshold_counts_only_detections_at_or_above_it():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    matched = np.array([True, False, True, False, True])
    result = best_f2(scores, matched, labels=4, map25=0.0, threshold=0.7)
    assert (result.precision, result.recall, result.threshold) == (pytest.approx(2 / 3), 0.5, 0.7)
    assert best_f2(scores, matched, labels=4, map25=0.0, threshold=0.95).f2 == 0.0


def test_score_counts_a_perfect_detection_of_every_pothole(tmp_path):
    pixels = np.full((3, WINDOW, WINDOW), 90, dtype=np.uint8)
    image = Image(pixels, from_origin(330000.0, 3063000.0, 0.02, 0.02), CRS.from_epsg(32645))
    boxes = np.array([[100.0, 100.0, 200.0, 200.0], [500.0, 500.0, 560.0, 580.0]])
    annotations = write_coco([(image, boxes)], tmp_path, CONFIG.tiling, CONFIG.evaluation.min_visible)
    detections = [[1, 100.0, 100.0, 100.0, 100.0, 0.9, 0], [1, 500.0, 500.0, 60.0, 80.0, 0.8, 0]]
    result = score(annotations, detections, MATCH_IOU)
    assert (result.recall, result.precision, result.map25) == (1.0, 1.0, pytest.approx(1.0))


@pytest.mark.parametrize(("tuned_f2", "keeps_tuned"), [(0.61, True), (0.6, False), (0.5, False)])
def test_finetune_keeps_the_base_unless_the_tuned_model_scores_higher(tmp_path, monkeypatch, tuned_f2, keeps_tuned):
    base, train = tmp_path / "base.pt", tmp_path / "train.json"
    train.write_text(json.dumps({"images": [{}] * 64}))
    monkeypatch.setattr(finetune_module.lightly_train, "train_object_detection", lambda **_: None)
    tuned = tmp_path / "run" / "exported_models" / "exported_best.pt"
    f2_of = {base: 0.6, tuned: tuned_f2}
    monkeypatch.setattr(
        finetune_module, "evaluate", lambda model, _annotations, _match_iou: Scores(f2_of[model], 0, 0, 0.5, 0)
    )
    kept = finetune_module.finetune(base, train, tmp_path / "val.json", tmp_path / "run", CONFIG)
    assert kept == (tuned if keeps_tuned else base)


def test_evaluate_scores_what_the_model_predicts_on_each_window(tmp_path, monkeypatch):
    pixels = np.full((3, WINDOW, WINDOW), 90, dtype=np.uint8)
    image = Image(pixels, from_origin(330000.0, 3063000.0, 0.02, 0.02), CRS.from_epsg(32645))
    annotations = write_coco(
        [(image, np.array([[100.0, 100.0, 200.0, 200.0]]))], tmp_path, CONFIG.tiling, CONFIG.evaluation.min_visible
    )

    class ExactModel:
        def predict(self, path, threshold):
            assert Path(path).is_file()
            return {"bboxes": torch.tensor([[100.0, 100.0, 200.0, 200.0]]), "scores": torch.tensor([0.9])}

    monkeypatch.setattr(finetune_module.lightly_train, "load_model", lambda _path: ExactModel())
    result = finetune_module.evaluate(tmp_path / "model.pt", annotations, MATCH_IOU)
    assert (result.recall, result.precision, result.threshold) == (1.0, 1.0, pytest.approx(0.9))


def test_finetune_trains_with_the_configured_epochs_and_augmentation(tmp_path, monkeypatch):
    base, train = tmp_path / "base.pt", tmp_path / "train.json"
    train.write_text(json.dumps({"images": [{}] * 64}))
    calls = []
    monkeypatch.setattr(finetune_module.lightly_train, "train_object_detection", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(finetune_module, "evaluate", lambda *_: Scores(0.5, 0, 0, 0.5, 0))
    config = load(overrides=["finetune.epochs=3", "finetune.precision=32-true"])
    finetune_module.finetune(base, train, tmp_path / "val.json", tmp_path / "run", config)
    assert (calls[0]["steps"], calls[0]["precision"]) == (3 * 2, "32-true")


def test_configured_augmentation_passes_lightly_train_validation():
    # Private LightlyTrain validator: it is the check train_object_detection applies to transform_args.
    from lightly_train._configs.validate import pydantic_model_validate
    from lightly_train._task_models.ltdetr_object_detection.transforms import LTDETRObjectDetectionTrainTransformArgs

    validated = pydantic_model_validate(
        LTDETRObjectDetectionTrainTransformArgs, finetune_module.transform_args(CONFIG.augmentation)
    )
    jitter = validated.scale_jitter
    assert jitter is not None
    assert [tuple(size) for size in jitter.sizes or ()] == [
        tuple(size) for size in CONFIG.augmentation["scale_jitter"]["sizes"]
    ]
