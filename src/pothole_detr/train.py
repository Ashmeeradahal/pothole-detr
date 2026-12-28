"""Five-fold cross-validation over the road groups of the Nepal dataset, as published."""

import json
import math
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download

from pothole_detr.config import Config, Dataset
from pothole_detr.finetune import evaluate, save_coco, train_detector

CHIP_SIDE = 2048  # pixels per side of the dataset's chips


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
    titles = set(table["item_title"])
    if set(group_of_title) != titles:
        raise RuntimeError(
            f"The road groups and the dataset's orthophotos differ: missing from the groups "
            f"{sorted(titles - set(group_of_title))}, not in the dataset {sorted(set(group_of_title) - titles)}"
        )
    table["group"] = table["item_title"].map(group_of_title)
    table["file_name"] = table["item_id"] + "/" + table["chip_id"] + ".jpg"
    extract_chips(local / "drone", folder / "images")
    return table


def extract_chips(parquet_folder: Path, images: Path) -> None:
    """Write each chip as `images / item_id / chip_id.jpg`, once; a `complete` marker records a finished run."""
    if (images / "complete").exists():
        return
    for path in sorted(parquet_folder.glob("*.parquet")):
        for item, chip, image in pd.read_parquet(path, columns=["item_id", "chip_id", "image"]).itertuples(index=False):
            if any(Path(name).name != name or name in ("", ".", "..") for name in (item, chip)):
                raise ValueError(f"unsafe chip name {item}/{chip}")
            (images / item).mkdir(parents=True, exist_ok=True)
            (images / item / f"{chip}.jpg").write_bytes(image["bytes"])
    (images / "complete").touch()


def write_fold_coco(table: pd.DataFrame, groups: list[str], category: int, path: Path) -> Path:
    chips = table[table["group"].isin(groups)]
    images = [
        {"id": int(image_id), "file_name": name, "width": CHIP_SIDE, "height": CHIP_SIDE}
        for image_id, name in chips["file_name"].items()
    ]
    potholes = [
        (int(image_id), damage["bbox"])
        for image_id, objects in chips["objects"].items()
        for damage in objects
        if damage["category"] == category
    ]
    return save_coco(path, images, potholes)


def train(train_json: Path, val_json: Path, images: Path, out: Path, config: Config) -> None:
    """Train LT-DETR from the COCO checkpoint in `train.model`, keeping the epoch with the best validation mAP."""
    settings = config.train
    steps_per_epoch = len(json.loads(train_json.read_text())["images"]) // settings.batch_size / settings.accumulation
    data = {
        split: {"annotations": str(path.resolve()), "images": str(images.resolve())}
        for split, path in [("train", train_json), ("val", val_json)]
    }
    logger_args = {"val_every_num_steps": math.ceil(steps_per_epoch)}
    steps = math.ceil(settings.epochs * steps_per_epoch)
    train_detector(settings.model, data, out, settings, config, steps, logger_args)


def fold_groups(groups: list[str], index: int) -> dict[str, list[str]]:
    """Fold `index` tests on group `index`, validates on the next group and trains on the rest."""
    test, val = groups[index], groups[(index + 1) % len(groups)]
    return {"train": [group for group in groups if group not in (test, val)], "val": [val], "test": [test]}


def crossvalidate(folder: Path, config: Config) -> pd.DataFrame:
    """Train and score each fold; the threshold comes from validation."""
    table, groups, rows = download(folder, config.dataset), list(config.dataset.groups), []
    category = config.dataset.category
    for index in range(len(groups)):
        splits = fold_groups(groups, index)
        coco = {
            split: write_fold_coco(table, members, category, folder / "coco" / f"fold{index + 1}_{split}.json")
            for split, members in splits.items()
        }
        run = folder / f"fold{index + 1}"
        train(coco["train"], coco["val"], folder / "images", run, config)
        model = run / "exported_models" / "exported_best.pt"
        threshold = evaluate(model, coco["val"], config.evaluation, folder / "images").threshold
        scores = evaluate(model, coco["test"], config.evaluation, folder / "images", threshold=threshold)
        rows.append({"fold": f"fold{index + 1}", "test": splits["test"][0], "val": splits["val"][0]} | asdict(scores))
        pd.DataFrame(rows).to_csv(folder / "fold_scores.csv", index=False)
    return pd.DataFrame(rows)
