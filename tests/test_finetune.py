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
    result = best_f2(scores, matched, label_count=4, average_precision=0.0)
    assert result.threshold == 0.5
    assert result.recall == pytest.approx(0.75)
    assert result.precision == pytest.approx(0.6)
    assert result.f2 == pytest.approx(5 * 0.6 * 0.75 / (4 * 0.6 + 0.75))


def test_write_coco_drops_boxes_mostly_cut_by_a_window_edge_and_keeps_windows_holding_them(tmp_path):
    pixels = np.full((3, WINDOW, WINDOW + 500), 90, dtype=np.uint8)
    pixels[:, :, WINDOW:] = 0
    image = Image(pixels, from_origin(330000.0, 3063000.0, 0.02, 0.02), CRS.from_epsg(32645))
    inside, mostly_cut = [100, 100, 200, 200], [WINDOW - 20, 300, WINDOW + 80, 400]
    path = write_coco(
        [(image, np.array([inside, mostly_cut], dtype=float))], tmp_path, CONFIG.tiling, CONFIG.evaluation.min_visible
    )
    coco = json.loads(path.read_text())
    assert [image["file_name"] for image in coco["images"]] == ["0_0_0.png", "0_0_768.png"]
    boxes = [(annotation["image_id"], annotation["bbox"]) for annotation in coco["annotations"]]
    assert boxes == [(1, [100, 100, 100, 100]), (2, [236, 300, 100, 100])]
    assert (tmp_path / "images" / "0_0_768.png").is_file()


def test_best_f2_at_a_given_threshold_counts_only_detections_at_or_above_it():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    matched = np.array([True, False, True, False, True])
    result = best_f2(scores, matched, label_count=4, average_precision=0.0, threshold=0.7)
    assert (result.precision, result.recall, result.threshold) == (pytest.approx(2 / 3), 0.5, 0.7)
    assert best_f2(scores, matched, label_count=4, average_precision=0.0, threshold=0.95).f2 == 0.0


def test_score_counts_a_perfect_detection_of_every_pothole(tmp_path):
    pixels = np.full((3, WINDOW, WINDOW), 90, dtype=np.uint8)
    image = Image(pixels, from_origin(330000.0, 3063000.0, 0.02, 0.02), CRS.from_epsg(32645))
    boxes = np.array([[100.0, 100.0, 200.0, 200.0], [500.0, 500.0, 560.0, 580.0]])
    annotations = write_coco([(image, boxes)], tmp_path, CONFIG.tiling, CONFIG.evaluation.min_visible)
    detections = [[1, 100.0, 100.0, 100.0, 100.0, 0.9, 0], [1, 500.0, 500.0, 60.0, 80.0, 0.8, 0]]
    result = score(annotations, detections, MATCH_IOU)
    assert (result.recall, result.precision, result.average_precision) == (1.0, 1.0, pytest.approx(1.0))


def test_score_counts_detections_past_the_hundredth_in_one_window(tmp_path):
    pixels = np.full((3, WINDOW, WINDOW), 90, dtype=np.uint8)
    image = Image(pixels, from_origin(330000.0, 3063000.0, 0.02, 0.02), CRS.from_epsg(32645))
    annotations = write_coco([(image, np.array([[100.0, 100.0, 200.0, 200.0]]))], tmp_path, CONFIG.tiling, 0.5)
    misses = [[1, 600.0, 600.0, 10.0, 10.0, 0.9, 0]] * 150
    result = score(annotations, [*misses, [1, 100.0, 100.0, 100.0, 100.0, 0.5, 0]], MATCH_IOU)
    assert result.recall == 1.0


@pytest.mark.parametrize(("tuned_f2", "keeps_tuned"), [(0.61, True), (0.6, False), (0.5, False)])
def test_finetune_keeps_the_base_unless_the_tuned_model_scores_higher(tmp_path, monkeypatch, tuned_f2, keeps_tuned):
    base, train = tmp_path / "base.pt", tmp_path / "train.json"
    train.write_text(json.dumps({"images": [{}] * 64}))
    monkeypatch.setattr(finetune_module.lightly_train, "train_object_detection", lambda **_: None)
    blends = []
    monkeypatch.setattr(
        finetune_module,
        "blend_checkpoints",
        lambda tuned, start, weight, out: blends.append((tuned, start, weight)) or out,
    )
    blended = tmp_path / "run" / "blended.pt"
    f2_of = {base: 0.6, blended: tuned_f2}
    monkeypatch.setattr(
        finetune_module, "evaluate", lambda model, _annotations, _settings: Scores(f2_of[model], 0, 0, 0.5, 0)
    )
    kept, scores = finetune_module.finetune(base, train, tmp_path / "val.json", tmp_path / "run", CONFIG)
    assert (kept, scores.f2) == ((blended, tuned_f2) if keeps_tuned else (base, 0.6))
    assert blends == [(tmp_path / "run" / "exported_models" / "exported_best.pt", base, CONFIG.finetune.blend)]


def save_checkpoint(path, **parameters):
    torch.save({"model_class_path": "LTDETR", "train_model": parameters}, path)
    return path


def test_blend_moves_float_weights_the_given_share_from_the_base_and_keeps_counters(tmp_path):
    base = save_checkpoint(tmp_path / "base.pt", weight=torch.zeros(3), updates=torch.tensor(5))
    tuned = save_checkpoint(tmp_path / "tuned.pt", weight=torch.full((3,), 4.0), updates=torch.tensor(90))
    for share, expected in [(0.0, 0.0), (0.25, 1.0), (1.0, 4.0)]:
        blended = torch.load(finetune_module.blend_checkpoints(tuned, base, share, tmp_path / f"{share}.pt"))
        assert torch.equal(blended["train_model"]["weight"], torch.full((3,), expected))
        assert blended["train_model"]["updates"] == 90
        assert blended["model_class_path"] == "LTDETR"


def test_blend_refuses_a_share_outside_zero_to_one(tmp_path):
    base = save_checkpoint(tmp_path / "base.pt", weight=torch.zeros(3))
    tuned = save_checkpoint(tmp_path / "tuned.pt", weight=torch.ones(3))
    with pytest.raises(ValueError, match="must lie in"):
        finetune_module.blend_checkpoints(tuned, base, 1.5, tmp_path / "blended.pt")


def test_blend_refuses_checkpoints_with_different_parameters(tmp_path):
    base = save_checkpoint(tmp_path / "base.pt", weight=torch.zeros(3))
    tuned = save_checkpoint(tmp_path / "tuned.pt", other=torch.zeros(3))
    with pytest.raises(ValueError, match="different parameters"):
        finetune_module.blend_checkpoints(tuned, base, 0.5, tmp_path / "blended.pt")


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
    result = finetune_module.evaluate(tmp_path / "model.pt", annotations, CONFIG.evaluation)
    assert (result.recall, result.precision, result.threshold) == (1.0, 1.0, pytest.approx(0.9))


def test_finetune_gives_lightly_train_absolute_paths_from_a_relative_output_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out" / "train").mkdir(parents=True)
    train = Path("out/train/annotations.json")
    train.write_text(json.dumps({"images": [{}] * 64}))
    calls = []
    monkeypatch.setattr(finetune_module.lightly_train, "train_object_detection", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(finetune_module, "blend_checkpoints", lambda _tuned, _start, _share, out: out)
    monkeypatch.setattr(finetune_module, "evaluate", lambda *_: Scores(0.5, 0, 0, 0.5, 0))
    finetune_module.finetune(Path("base.pt"), train, Path("out/val/annotations.json"), Path("out/run"), CONFIG)
    split = calls[0]["data"]["train"]
    assert split == {
        "annotations": str(tmp_path / "out" / "train" / "annotations.json"),
        "images": str(tmp_path / "out" / "train" / "images"),
    }


def test_finetune_trains_with_the_configured_epochs_and_augmentation(tmp_path, monkeypatch):
    base, train = tmp_path / "base.pt", tmp_path / "train.json"
    train.write_text(json.dumps({"images": [{}] * 64}))
    calls = []
    monkeypatch.setattr(finetune_module.lightly_train, "train_object_detection", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(finetune_module, "blend_checkpoints", lambda _tuned, _start, _share, out: out)
    monkeypatch.setattr(finetune_module, "evaluate", lambda *_: Scores(0.5, 0, 0, 0.5, 0))
    config = load(overrides=["finetune.epochs=3", "finetune.precision=32-true", "finetune.num_workers=0"])
    finetune_module.finetune(base, train, tmp_path / "val.json", tmp_path / "run", config)
    assert (calls[0]["steps"], calls[0]["precision"]) == (3 * 2, "32-true")
    assert calls[0]["model_args"]["scheduler_name"] == "linear"
    assert calls[0]["num_workers"] == 0
    assert calls[0]["transform_args"] == finetune_module.transform_args(config.augmentation)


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


def test_write_coco_keeps_a_mostly_empty_window_that_holds_a_pothole(tmp_path):
    pixels = np.full((3, 400, 400), 90, dtype=np.uint8)
    image = Image(pixels, from_origin(330000.0, 3063000.0, 0.02, 0.02), CRS.from_epsg(32645))
    path = write_coco(
        [(image, np.array([[100.0, 100.0, 150.0, 150.0]]))], tmp_path, CONFIG.tiling, CONFIG.evaluation.min_visible
    )
    coco = json.loads(path.read_text())
    assert (len(coco["images"]), len(coco["annotations"])) == (1, 1)


def test_write_coco_drops_mostly_empty_windows_without_potholes(tmp_path):
    pixels = np.full((3, WINDOW, WINDOW + 500), 90, dtype=np.uint8)
    pixels[:, :, WINDOW:] = 0
    image = Image(pixels, from_origin(330000.0, 3063000.0, 0.02, 0.02), CRS.from_epsg(32645))
    path = write_coco([(image, np.empty((0, 4)))], tmp_path, CONFIG.tiling, CONFIG.evaluation.min_visible)
    assert [image["file_name"] for image in json.loads(path.read_text())["images"]] == ["0_0_0.png"]


def test_loss_history_averages_each_epoch_over_the_validation_loss_terms(tmp_path):
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(tmp_path))
    for step, (vfl, bbox, giou) in enumerate([(0.4, 0.1, 0.3), (0.2, 0.1, 0.1), (0.3, 0.0, 0.0), (0.1, 0.0, 0.1)]):
        writer.add_scalar("train_loss", 99.0, step)
        for term, value in zip(finetune_module.LOSS_TERMS, (vfl, bbox, giou), strict=True):
            writer.add_scalar(f"train_loss/{term}", value, step)
    writer.add_scalar("val_loss", 0.5, 1)
    writer.add_scalar("val_loss", 0.3, 3)
    writer.close()
    train, validation = finetune_module.loss_history(tmp_path)
    assert train == [pytest.approx(0.6), pytest.approx(0.25)]
    assert validation == [pytest.approx(0.5), pytest.approx(0.3)]


def test_loss_history_refuses_a_non_finite_train_loss(tmp_path):
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(tmp_path))
    for term in finetune_module.LOSS_TERMS:
        writer.add_scalar(f"train_loss/{term}", float("nan"), 0)
    writer.add_scalar("val_loss", 0.5, 0)
    writer.close()
    with pytest.raises(ValueError, match="non-finite"):
        finetune_module.loss_history(tmp_path)


def test_evaluate_counts_a_near_copy_as_a_false_alarm_only_when_overlaps_are_kept(tmp_path, monkeypatch):
    pixels = np.full((3, WINDOW, WINDOW), 90, dtype=np.uint8)
    image = Image(pixels, from_origin(330000.0, 3063000.0, 0.02, 0.02), CRS.from_epsg(32645))
    annotations = write_coco(
        [(image, np.array([[100.0, 100.0, 200.0, 200.0]]))], tmp_path, CONFIG.tiling, CONFIG.evaluation.min_visible
    )

    class CopyingModel:
        def predict(self, path, threshold):
            boxes = torch.tensor([[100.0, 100.0, 200.0, 200.0], [101.0, 100.0, 201.0, 200.0]])
            return {"bboxes": boxes, "scores": torch.tensor([0.9, 0.8])}

    monkeypatch.setattr(finetune_module.lightly_train, "load_model", lambda _path: CopyingModel())
    precision = {}
    for overlap_iou in [0.5, None]:
        settings = load(
            overrides=[f"evaluation.overlap_iou={'null' if overlap_iou is None else overlap_iou}"]
        ).evaluation
        precision[overlap_iou] = finetune_module.evaluate(
            tmp_path / "m.pt", annotations, settings, threshold=0.5
        ).precision
    assert precision == {0.5: 1.0, None: 0.5}
