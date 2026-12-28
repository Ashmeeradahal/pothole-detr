"""Fine-tuning to a new area, scoring and ONNX export; needs the `train` extra."""

import contextlib
import io
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightly_train
import numpy as np
import torch
from PIL import Image as PILImage
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from pothole_detr.config import Config, Evaluation, Training
from pothole_detr.data import Image, Tiling, windows
from pothole_detr.predict import drop_overlaps

# Lowest confidence asked of the model when scoring, so the precision-recall curve covers every detection.
LOWEST_SCORE = 0.001


def transform_args(augmentation: dict[str, Any]) -> dict[str, Any]:
    """LightlyTrain transform arguments from the config, whose scale jitter sizes it expects as tuples."""
    jitter = augmentation["scale_jitter"]
    return augmentation | {"scale_jitter": jitter | {"sizes": [tuple(size) for size in jitter["sizes"]]}}


@dataclass(frozen=True)
class Scores:
    f2: float
    precision: float
    recall: float
    threshold: float
    average_precision: float


def blend_checkpoints(tuned: Path, base: Path, share: float, out: Path) -> Path:
    """Save at `out` the weights `share` of the way from `base` to `tuned` (WiSE-FT, Wortsman et al. 2022).

    Only float tensors are blended; counters keep the tuned value.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"blend share must lie in [0, 1], got {share}")
    tuned_state, base_state = (torch.load(path, map_location="cpu") for path in (tuned, base))
    if tuned_state["train_model"].keys() != base_state["train_model"].keys():
        raise ValueError(f"{tuned} and {base} hold different parameters")
    tuned_state["train_model"] = {
        key: torch.lerp(base_state["train_model"][key], value, share)
        if torch.is_tensor(value) and value.is_floating_point()
        else value
        for key, value in tuned_state["train_model"].items()
    }
    torch.save(tuned_state, out)
    return out


def save_coco(path: Path, images: list[dict[str, Any]], boxes: list[tuple[int, Sequence[float]]]) -> Path:
    """Write COCO annotations for `images`, with one pothole per `(image_id, (x, y, width, height))`."""
    annotations = [
        {
            "id": index,
            "image_id": image_id,
            "category_id": 0,
            "bbox": [float(value) for value in box],
            "area": float(box[2] * box[3]),
            "iscrowd": 0,
        }
        for index, (image_id, box) in enumerate(boxes, start=1)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"images": images, "annotations": annotations, "categories": [{"id": 0, "name": "pothole"}]})
    )
    return path


def train_detector(
    model: str,
    data: dict[str, Any],
    out: Path,
    settings: Training,
    config: Config,
    steps: int,
    logger_args: dict[str, int],
) -> None:
    """One LightlyTrain run with a frozen backbone; it keeps the epoch with the best validation mAP."""
    lightly_train.train_object_detection(
        out=out,
        data={"format": "coco"} | data,
        model=model,
        steps=steps,
        batch_size=settings.batch_size,
        gradient_accumulation_steps=settings.accumulation,
        seed=settings.seed,
        precision=settings.precision,
        num_workers=settings.num_workers,
        transform_args=transform_args(config.augmentation),
        metric_args={"map": {"iou_thresholds": [config.evaluation.match_iou]}},
        model_args={
            "backbone_freeze": True,
            "lr": settings.learning_rate,
            "weight_decay": settings.weight_decay,
            "scheduler_name": settings.scheduler,
        },
        logger_args=logger_args,
        overwrite=True,
    )


def write_coco(sources: Sequence[tuple[Image, np.ndarray]], folder: Path, tiling: Tiling, min_visible: float) -> Path:
    """Save the windows of each `(image, pixel boxes)` pair as PNGs with COCO annotations; return the annotations file.

    Windows without boxes stay in as negatives, except those mostly outside the orthophoto.

    A box cut by a window edge is kept when at least `min_visible` of it lies inside.
    """
    side = tiling.window
    (folder / "images").mkdir(parents=True, exist_ok=True)
    images, found = [], []
    for source_index, (image, boxes) in enumerate(sources):
        for row, column, pixels in windows(image, tiling):
            shifted = boxes - [column, row, column, row]
            clipped = shifted.clip(0, side)
            visible = np.prod(clipped[:, 2:] - clipped[:, :2], axis=1) / np.prod(
                shifted[:, 2:] - shifted[:, :2], axis=1
            )
            kept = clipped[visible >= min_visible]
            if not len(kept) and (pixels.max(axis=0) == 0).mean() > 0.5:
                continue
            image_id = len(images) + 1
            file_name = f"{source_index}_{row}_{column}.png"
            images.append({"id": image_id, "file_name": file_name, "width": side, "height": side})
            PILImage.fromarray(pixels.transpose(1, 2, 0)).save(folder / "images" / file_name)
            found += [(image_id, (x1, y1, x2 - x1, y2 - y1)) for x1, y1, x2, y2 in kept]
    return save_coco(folder / "annotations.json", images, found)


def finetune(base: Path, train: Path, validation: Path, out: Path, config: Config) -> tuple[Path, Scores]:
    """Fine-tune the LightlyTrain model `base` with `config.finetune`, then blend the result back towards `base`.

    Returns the blend and its validation scores when its validation F2 beats `base`, otherwise `base` and its scores.
    """
    settings = config.finetune
    images = len(json.loads(train.read_text())["images"])
    steps_per_epoch = math.ceil(images / (settings.batch_size * settings.accumulation))
    data = {
        # Absolute, since LightlyTrain reads a relative image folder against the annotation file's folder.
        split: {"annotations": str(path.resolve()), "images": str((path.parent / "images").resolve())}
        for split, path in [("train", train), ("val", validation)]
    }
    logger_args = {"log_every_num_steps": 1, "val_every_num_steps": steps_per_epoch}
    train_detector(str(base), data, out, settings, config, settings.epochs * steps_per_epoch, logger_args)
    blended = blend_checkpoints(out / "exported_models" / "exported_best.pt", base, settings.blend, out / "blended.pt")
    blended_scores = evaluate(blended, validation, config.evaluation)
    base_scores = evaluate(base, validation, config.evaluation)
    return (blended, blended_scores) if blended_scores.f2 > base_scores.f2 else (base, base_scores)


def evaluate(
    model_path: Path,
    annotations: Path,
    settings: Evaluation,
    images: Path | None = None,
    threshold: float | None = None,
) -> Scores:
    """F2, precision and recall at `threshold` (else at the best one), and mAP, matching at `settings.match_iou`.

    Images are read from `images`, by default the `images` folder beside `annotations`.
    """
    images = images or annotations.parent / "images"
    model = lightly_train.load_model(str(model_path))
    results = []
    for image in json.loads(annotations.read_text())["images"]:
        found = model.predict(str(images / image["file_name"]), threshold=LOWEST_SCORE)  # ty: ignore[unknown-argument]  # load_model is typed as the base class
        boxes, scores = found["bboxes"].cpu().numpy(), found["scores"].cpu().numpy()
        if settings.overlap_iou is not None:
            kept = drop_overlaps(boxes, scores, settings.overlap_iou)
            boxes, scores = boxes[kept], scores[kept]
        for (x1, y1, x2, y2), confidence in zip(boxes.tolist(), scores.tolist(), strict=True):
            results.append([image["id"], x1, y1, x2 - x1, y2 - y1, confidence, 0])
    return score(annotations, results, settings.match_iou, threshold)


def score(annotations: Path, results: list[list[float]], match_iou: float, threshold: float | None = None) -> Scores:
    """Scores of `[image_id, x, y, width, height, score, category]` detections against the COCO `annotations`."""
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO(str(annotations))
    if not truth.dataset["annotations"]:
        raise ValueError(f"{annotations} has no potholes to score against")
    if not results:
        empty_threshold = 1.0 if threshold is None else threshold
        return Scores(f2=0.0, precision=0.0, recall=0.0, threshold=empty_threshold, average_precision=0.0)
    detections_per_image = np.bincount(np.array(results)[:, 0].astype(int)).max()
    with contextlib.redirect_stdout(io.StringIO()):
        evaluation = COCOeval(truth, truth.loadRes(np.array(results)), "bbox")
        evaluation.params.iouThrs = np.array([match_iou])
        # COCO keeps 100 detections per image by default; the model gives up to 300.
        evaluation.params.maxDets = [int(detections_per_image)]
        evaluation.evaluate()
        evaluation.accumulate()
    per_image = [image for image in evaluation.evalImgs if image and image["aRng"] == evaluation.params.areaRng[0]]
    scores = np.concatenate([image["dtScores"] for image in per_image])
    matched = np.concatenate([image["dtMatches"][0] > 0 for image in per_image])
    curve = np.asarray(evaluation.eval["precision"])[0, :, 0, 0, -1]
    label_count = len(truth.dataset["annotations"])
    return best_f2(scores, matched, label_count, float(curve[curve > -1].mean()), threshold)


def best_f2(
    scores: np.ndarray, matched: np.ndarray, label_count: int, average_precision: float, threshold: float | None = None
) -> Scores:
    """Scores at `threshold`, else at the threshold with the highest F2, given each detection's score and match."""
    order = np.argsort(-scores, kind="mergesort")
    found = np.cumsum(matched[order])
    precision = found / np.arange(1, len(found) + 1)
    recall = found / label_count
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    if threshold is None:
        best = int(f2.argmax())
    elif (kept := int((scores >= threshold).sum())) == 0:
        return Scores(f2=0.0, precision=0.0, recall=0.0, threshold=threshold, average_precision=average_precision)
    else:
        best = kept - 1
    return Scores(
        f2=float(f2[best]),
        precision=float(precision[best]),
        recall=float(recall[best]),
        threshold=float(scores[order][best]) if threshold is None else threshold,
        average_precision=average_precision,
    )


# The validation loss sums these terms; the logged train loss also holds auxiliary decoder and denoising terms.
LOSS_TERMS = ("loss_vfl", "loss_bbox", "loss_giou")


def loss_history(run: Path) -> tuple[list[float], list[float]]:
    """Per-epoch train and validation losses from the LightlyTrain run folder `run`, over the same loss terms."""
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    validation = events.Scalars("val_loss")
    steps = np.array([scalar.step for scalar in events.Scalars(f"train_loss/{LOSS_TERMS[0]}")])
    train = np.sum([[scalar.value for scalar in events.Scalars(f"train_loss/{term}")] for term in LOSS_TERMS], axis=0)
    if not np.isfinite(train).all():
        raise ValueError(f"non-finite train loss logged in {run}")
    epoch = np.searchsorted([scalar.step for scalar in validation], steps)
    return [float(train[epoch == index].mean()) for index in range(len(validation))], [
        scalar.value for scalar in validation
    ]


def export_onnx(model_path: Path, out: Path) -> None:
    lightly_train.load_model(str(model_path), device="cpu").export_onnx(out, precision="fp32")  # ty: ignore[not-callable]  # typed as the base class
