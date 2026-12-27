"""Command line: `pothole-detr predict | split | evaluate | finetune | export | train`."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from pothole_detr import config as configuration
from pothole_detr.data import read_areas, split_areas


def main() -> None:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--config",
        type=Path,
        default=configuration.PACKAGED_CONFIG,
        help="YAML settings, by default the packaged config.yaml",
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

    evaluate = commands.add_parser("evaluate", parents=[shared], help="score a model on labelled areas")
    evaluate.add_argument("model", type=Path)
    evaluate.add_argument("--imagery", nargs="+", required=True)
    evaluate.add_argument("--labels", type=Path, required=True)
    evaluate.add_argument("--areas", type=Path, required=True)
    evaluate.add_argument("--threshold", type=float, required=True, help="confidence threshold chosen on validation")
    evaluate.add_argument("--out", type=Path, required=True)

    finetune = commands.add_parser("finetune", parents=[shared], help="fine-tune on labelled areas of an orthophoto")
    finetune.add_argument("base", type=Path)
    finetune.add_argument("--imagery", nargs="+", required=True)
    finetune.add_argument("--labels", type=Path, required=True)
    finetune.add_argument("--train-areas", type=Path, required=True)
    finetune.add_argument("--val-areas", type=Path, required=True)
    finetune.add_argument("--out", type=Path, required=True)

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

    def coco(areas: Path, folder: Path) -> Path:
        sources = read_areas(arguments.imagery, arguments.labels, areas, config.tiling)
        return tuning.write_coco(sources, folder, config.tiling, config.evaluation.min_visible)

    match_iou = config.evaluation.match_iou
    if arguments.command == "evaluate":
        scores = tuning.evaluate(
            arguments.model, coco(arguments.areas, arguments.out), match_iou, threshold=arguments.threshold
        )
        print(json.dumps(asdict(scores), indent=2))
    elif arguments.command == "finetune":
        validation = coco(arguments.val_areas, arguments.out / "val")
        train_annotations = coco(arguments.train_areas, arguments.out / "train")
        kept = tuning.finetune(arguments.base, train_annotations, validation, arguments.out / "run", config)
        configuration.save(config, arguments.out / "config.yaml")
        print(f"kept {kept}")
        print(json.dumps({"validation": asdict(tuning.evaluate(kept, validation, match_iou))}, indent=2))
    else:
        tuning.export_onnx(arguments.model, arguments.out)
