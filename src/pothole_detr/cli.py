"""Command line: `pothole-detr predict | split | evaluate | finetune | export | train`."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from pothole_detr import config as configuration
from pothole_detr.data import read_areas, split_areas

KEPT_MODEL = "model.pt"  # link in inputs.out to the model `finetune` kept, which `evaluate` scores by default


def main() -> None:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--config",
        type=Path,
        help="YAML file layered over the packaged config.yaml, e.g. a run file with the inputs section",
    )
    shared.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="e.g. finetune.epochs=10")
    parser = argparse.ArgumentParser(prog="pothole-detr")
    commands = parser.add_subparsers(dest="command", required=True)

    predict = commands.add_parser(
        "predict", parents=[shared], help="detect potholes in RGB GeoTIFFs with the ONNX model"
    )
    predict.add_argument("model", type=Path)
    predict.add_argument("images", type=Path, nargs="+")
    predict.add_argument("--threshold", type=float, required=True)
    predict.add_argument("--out", type=Path, required=True)

    split = commands.add_parser("split", parents=[shared], help="split labelled ground into train, val and test areas")
    split.add_argument("labels", type=Path)
    split.add_argument("--out", type=Path, required=True)

    evaluate = commands.add_parser(
        "evaluate", parents=[shared], help="score a model on inputs.areas.test at evaluation.threshold"
    )
    evaluate.add_argument("model", type=Path, nargs="?", help="by default the model `finetune` kept in inputs.out")

    commands.add_parser("finetune", parents=[shared], help="fine-tune inputs.checkpoint on inputs.areas.train and val")

    export = commands.add_parser("export", parents=[shared], help="export a LightlyTrain model to ONNX")
    export.add_argument("model", type=Path)
    export.add_argument("out", type=Path)

    train = commands.add_parser("train", parents=[shared], help="five-fold cross-validation on the Nepal dataset")
    train.add_argument("--out", type=Path, required=True)

    arguments = parser.parse_args()
    config = configuration.load(arguments.config, arguments.set)

    if arguments.command == "predict":
        import onnxruntime

        from pothole_detr.predict import predict as run

        session = onnxruntime.InferenceSession(str(arguments.model), providers=["CPUExecutionProvider"])
        potholes = run(session, arguments.images, arguments.threshold, config.tiling)
        arguments.out.write_text(json.dumps(potholes))
        return

    if arguments.command == "split":
        arguments.out.mkdir(parents=True, exist_ok=True)
        blocks = split_areas(arguments.labels, config.split.block, config.split.shares, config.split.seed)
        for name, areas in blocks.items():
            (arguments.out / f"{name}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": areas}))
            print(f"{name}: {len(areas)} blocks")
        return

    if arguments.command == "train":
        from pothole_detr.train import crossvalidate

        arguments.out.mkdir(parents=True, exist_ok=True)
        configuration.save(config, arguments.out / "config.yaml")
        print(crossvalidate(arguments.out, config).to_string(index=False))
        return

    from pothole_detr import finetune as tuning

    if arguments.command == "export":
        tuning.export_onnx(arguments.model, arguments.out)
        return

    inputs = config.inputs

    def required(value: str | None, key: str) -> str:
        if not value:
            parser.error(f"set inputs.{key} in a --config file or with --set inputs.{key}=...")
        return value

    out = Path(required(inputs.out, "out"))
    if not inputs.imagery:
        parser.error("set inputs.imagery in a --config file or with --set inputs.imagery=[...]")

    def coco(areas: str, folder: Path) -> Path:
        sources = read_areas(inputs.imagery, required(inputs.labels, "labels"), areas, config.tiling)
        return tuning.write_coco(sources, folder, config.tiling, config.evaluation.min_visible)

    match_iou = config.evaluation.match_iou
    if arguments.command == "evaluate":
        model = arguments.model or out / KEPT_MODEL
        test = coco(required(inputs.areas.test, "areas.test"), out / "test")
        scores = tuning.evaluate(model, test, match_iou, threshold=config.evaluation.threshold)
        print(json.dumps({"model": str(model), "test": asdict(scores)}, indent=2))
    elif arguments.command == "finetune":
        base = Path(required(inputs.checkpoint, "checkpoint"))
        # Saved first: `save` refuses an existing file, so a reused output folder stops before any training.
        out.mkdir(parents=True, exist_ok=True)
        configuration.save(config, out / "config.yaml")
        validation = coco(required(inputs.areas.val, "areas.val"), out / "val")
        train_annotations = coco(required(inputs.areas.train, "areas.train"), out / "train")
        kept = tuning.finetune(base, train_annotations, validation, out / "run", config)
        (out / KEPT_MODEL).symlink_to(os.path.relpath(kept, out))
        print(f"kept {'the base model' if kept == base else kept}, linked as {out / KEPT_MODEL}")
        print(json.dumps({"validation": asdict(tuning.evaluate(kept, validation, match_iou))}, indent=2))
