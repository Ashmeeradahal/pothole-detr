"""Five-fold cross-validation over the road groups of the Nepal dataset, as published."""

import json
import math
from dataclasses import asdict
from pathlib import Path

import lightly_train
import pandas as pd
from huggingface_hub import snapshot_download

from pothole_detr.config import Config, Dataset
from pothole_detr.finetune import evaluate, transform_args


def download(folder: Path, dataset: Dataset) -> pd.DataFrame:
    """Chips of the pinned dataset revision as JPEGs under `folder / "images"`, one row per chip."""
    local = Path(
        snapshot_download(
            dataset.name,
            repo_type="dataset",
            revision=dataset.revision,
            allow_patterns=["drone/*"],
            local_dir=folder / "dataset",
        )
    )
    table = pd.read_parquet(local / "drone", columns=["chip_id", "item_id", "item_title", "objects"]).reset_index(
        drop=True
    )
    group_of_title = {title: group for group, titles in dataset.groups.items() for title in titles}
    if sorted(group_of_title) != sorted(table["item_title"].unique()):
        raise RuntimeError("The road groups and the dataset's orthophotos differ")
    table["group"] = table["item_title"].map(group_of_title)
    table["file_name"] = table["item_id"] + "/" + table["chip_id"] + ".jpg"
    images = folder / "images"
    if not (images / "complete").exists():
        for path in sorted((local / "drone").glob("*.parquet")):
            for item, chip, image in pd.read_parquet(path, columns=["item_id", "chip_id", "image"]).itertuples(
                index=False
            ):
                (images / item).mkdir(parents=True, exist_ok=True)
                (images / item / f"{chip}.jpg").write_bytes(image["bytes"])
        (images / "complete").touch()
    return table


def write_fold_coco(table: pd.DataFrame, groups: list[str], category: int, path: Path) -> Path:
    chips = table[table["group"].isin(groups)]
    potholes = [
        (image_id, damage["bbox"])
        for image_id, objects in chips["objects"].items()
        for damage in objects
        if damage["category"] == category
    ]
    coco = {
        "images": [
            {"id": int(image_id), "file_name": name, "width": 2048, "height": 2048}
            for image_id, name in chips["file_name"].items()
        ],
        "annotations": [
            {
                "id": index,
                "image_id": int(image_id),
                "category_id": 0,
                "bbox": [float(value) for value in box],
                "area": float(box[2] * box[3]),
                "iscrowd": 0,
            }
            for index, (image_id, box) in enumerate(potholes, start=1)
        ],
        "categories": [{"id": 0, "name": "pothole"}],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(coco))
    return path


def train(train_json: Path, val_json: Path, images: Path, out: Path, config: Config) -> None:
    """Train LT-DETR with a frozen backbone; the kept epoch has the best validation mAP at `evaluation.match_iou`."""
    settings = config.train
    steps_per_epoch = len(json.loads(train_json.read_text())["images"]) // settings.batch_size / settings.accumulation
    steps = math.ceil(settings.epochs * steps_per_epoch)
    lightly_train.train_object_detection(
        out=out,
        data={"format": "coco"}
        | {
            split: {"annotations": str(path), "images": str(images)}
            for split, path in [("train", train_json), ("val", val_json)]
        },
        model=settings.model,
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
        logger_args={"val_every_num_steps": math.ceil(steps_per_epoch)},
        overwrite=True,
    )


def crossvalidate(folder: Path, config: Config) -> pd.DataFrame:
    """Fold k tests on group k, validates on group k + 1 and trains on the rest; the threshold comes from validation."""
    table, groups, rows = download(folder, config.dataset), list(config.dataset.groups), []
    category, match_iou = config.dataset.category, config.evaluation.match_iou
    for index, test in enumerate(groups):
        val = groups[(index + 1) % len(groups)]
        splits = {"train": [group for group in groups if group not in (test, val)], "val": [val], "test": [test]}
        coco = {
            split: write_fold_coco(table, members, category, folder / "coco" / f"fold{index + 1}_{split}.json")
            for split, members in splits.items()
        }
        run = folder / f"fold{index + 1}"
        train(coco["train"], coco["val"], folder / "images", run, config)
        model = run / "exported_models" / "exported_best.pt"
        threshold = evaluate(model, coco["val"], match_iou, folder / "images").threshold
        scores = evaluate(model, coco["test"], match_iou, folder / "images", threshold=threshold)
        rows.append({"fold": f"fold{index + 1}", "test": test, "val": val} | asdict(scores))
        pd.DataFrame(rows).to_csv(folder / "fold_scores.csv", index=False)
    return pd.DataFrame(rows)
