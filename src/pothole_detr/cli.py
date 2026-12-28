import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from pothole_detr import config as configuration
from pothole_detr.config import Config
from pothole_detr.data import read_areas, split_areas

KEPT_MODEL = "model.pt"


def build_parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--config",
        type=Path,
        help="YAML file layered over the packaged config.yaml, e.g. a run file with the inputs section",
    )
    shared.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="e.g. finetune.epochs=10")
    parser = argparse.ArgumentParser(prog="pothole-detr")
    commands = parser.add_subparsers(dest="command", required=True)

    predict = commands.add_parser("predict", parents=[shared], help="detect potholes in RGB GeoTIFFs")
    predict.add_argument("images", nargs="+", help="orthophotos of one area")
    predict.add_argument("--model", type=Path, help="ONNX model, by default the released one")
    predict.add_argument("--threshold", type=float, help="by default evaluation.threshold")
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
    return parser


def refuse_existing(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists")


def require_input[T](parser: argparse.ArgumentParser, value: T | None, key: str) -> T:
    if not value:
        parser.error(f"set inputs.{key} in a --config file or with --set inputs.{key}=...")
    return value


def released_or_given(config: Config) -> Path:
    if config.inputs.checkpoint:
        return Path(config.inputs.checkpoint)
    return configuration.released_file(config.weights, "checkpoint.pt")


def write_area_chips(
    parser: argparse.ArgumentParser, config: Config, areas: str | None, key: str, folder: Path
) -> Path:
    """COCO chips of the labelled areas in `inputs.areas.<key>`, written into `folder`."""
    from pothole_detr.finetune import write_coco

    imagery = require_input(parser, config.inputs.imagery, "imagery")
    labels = require_input(parser, config.inputs.labels, "labels")
    sources = read_areas(imagery, labels, require_input(parser, areas, f"areas.{key}"), config.tiling)
    return write_coco(sources, folder, config.tiling, config.evaluation.min_visible)


def run_predict(arguments: argparse.Namespace, config: Config) -> None:
    import onnxruntime

    from pothole_detr.predict import predict

    refuse_existing(arguments.out)
    model = arguments.model or configuration.released_file(config.weights, "model.onnx")
    threshold = config.evaluation.threshold if arguments.threshold is None else arguments.threshold
    session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    potholes = predict(session, arguments.images, threshold, config.tiling, config.evaluation.overlap_iou)
    arguments.out.write_text(json.dumps(potholes))


def run_split(arguments: argparse.Namespace, config: Config) -> None:
    blocks = split_areas(arguments.labels, config.split.block, config.split.shares, config.split.seed)
    for name in blocks:
        refuse_existing(arguments.out / f"{name}.geojson")
    arguments.out.mkdir(parents=True, exist_ok=True)
    for name, areas in blocks.items():
        (arguments.out / f"{name}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": areas}))
        print(f"{name}: {len(areas)} blocks")


def run_train(arguments: argparse.Namespace, config: Config) -> None:
    from pothole_detr.train import crossvalidate

    arguments.out.mkdir(parents=True, exist_ok=True)
    configuration.save(config, arguments.out / "config.yaml")
    print(crossvalidate(arguments.out, config).to_string(index=False))


def run_evaluate(parser: argparse.ArgumentParser, arguments: argparse.Namespace, config: Config) -> None:
    from pothole_detr.finetune import evaluate

    out = Path(require_input(parser, config.inputs.out, "out"))
    model = arguments.model or out / KEPT_MODEL
    test = write_area_chips(parser, config, config.inputs.areas.test, "test", out / "test")
    scores = evaluate(model, test, config.evaluation, threshold=config.evaluation.threshold)
    print(json.dumps({"model": str(model), "test": asdict(scores)}, indent=2))


def run_finetune(parser: argparse.ArgumentParser, config: Config) -> None:
    from pothole_detr.finetune import finetune

    out = Path(require_input(parser, config.inputs.out, "out"))
    inputs = config.inputs
    for key, value in [
        ("imagery", inputs.imagery),
        ("labels", inputs.labels),
        ("areas.train", inputs.areas.train),
        ("areas.val", inputs.areas.val),
    ]:
        require_input(parser, value, key)
    # Saved first: `save` refuses an existing file, so a reused output folder stops before any download or training.
    out.mkdir(parents=True, exist_ok=True)
    configuration.save(config, out / "config.yaml")
    base = released_or_given(config)
    validation = write_area_chips(parser, config, config.inputs.areas.val, "val", out / "val")
    train = write_area_chips(parser, config, config.inputs.areas.train, "train", out / "train")
    kept, scores = finetune(base, train, validation, out / "run", config)
    (out / KEPT_MODEL).symlink_to(os.path.relpath(kept, out))
    print(f"kept {'the base model' if kept == base else kept}, linked as {out / KEPT_MODEL}")
    print(json.dumps({"validation": asdict(scores)}, indent=2))


def main() -> None:
    parser = build_parser()
    arguments = parser.parse_args()
    config = configuration.load(arguments.config, arguments.set)
    if arguments.command == "predict":
        run_predict(arguments, config)
    elif arguments.command == "split":
        run_split(arguments, config)
    elif arguments.command == "train":
        run_train(arguments, config)
    elif arguments.command == "export":
        from pothole_detr.finetune import export_onnx

        refuse_existing(arguments.out)
        export_onnx(arguments.model, arguments.out)
    elif arguments.command == "evaluate":
        run_evaluate(parser, arguments, config)
    elif arguments.command == "finetune":
        run_finetune(parser, config)
