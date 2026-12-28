# pothole-detr

Detects potholes in nadir drone orthophotos and returns one box per pothole as GeoJSON. The detector is LT-DETR from [LightlyTrain](https://github.com/lightly-ai/lightly-train) 0.18.2: a frozen DINOv3 ConvNeXt-Tiny backbone with an RT-DETRv2 decoder, trained on [Road surface damage in Nepal](https://huggingface.co/datasets/ashmeera/roadsurfacenepal). The released weights are on [Hugging Face](https://huggingface.co/ashmeera/pothole-detr).

## Installation

```bash
uv add "pothole-detr @ git+https://github.com/Ashmeeradahal/pothole-detr"
uv add "pothole-detr[train] @ git+https://github.com/Ashmeeradahal/pothole-detr"
```

The first line installs prediction, which runs the ONNX model with numpy, rasterio and onnxruntime and reads its settings with OmegaConf. The `train` extra adds PyTorch and LightlyTrain for fine-tuning, scoring and training.

## Configuration

All settings live in one YAML file, [`config.yaml`](src/pothole_detr/config.yaml), which holds the values of the released model. Every command reads it, and `--set` changes single values:

```bash
pothole-detr finetune checkpoint.pt ... --set finetune.epochs=10 --set finetune.precision=32-true
pothole-detr finetune checkpoint.pt ... --config my-config.yaml
```

The sections are `tiling` (resolution and windows), `evaluation`, `augmentation`, `train`, `finetune`, `split` and `dataset`. Unknown keys and values of the wrong type stop the command with an error. `finetune` and `train` save the settings they ran with as `config.yaml` in their output folder.

The model was trained on 2048 px chips at 1 cm per pixel, resized to 1024 px, so it sees 2 cm per pixel. Each orthophoto is resampled to 2 cm before detection, with Mercator rasters corrected for latitude. Orthophotos coarser than 5.6 cm, the coarsest imagery in the training data, are refused. Rasters must be 8-bit RGB in a metric, Mercator or longitude and latitude CRS; longitude and latitude rasters are warped to Web Mercator as they are read. `predict` reads orthophotos in overlapping blocks of 150 m (`tiling.block`) and keeps each pothole in the one block whose central part holds it, so memory use stays the same for any orthophoto size.

## Usage

```bash
pothole-detr predict model.onnx orthophoto.tif --threshold 0.307 --out potholes.geojson
pothole-detr split labels.geojson --out areas
pothole-detr finetune checkpoint.pt --imagery orthophoto.tif --labels labels.geojson --train-areas areas/train.geojson --val-areas areas/val.geojson --out run
pothole-detr evaluate run/run/exported_models/exported_best.pt --imagery orthophoto.tif --labels labels.geojson --areas areas/test.geojson --threshold 0.307 --out scores
pothole-detr export run/run/exported_models/exported_best.pt model.onnx
pothole-detr train --out crossval
```

Labels are GeoJSON polygons in EPSG:4326, one per pothole; each becomes its axis-aligned bounding box. `split` lays a grid of square blocks over the labels and assigns the blocks that hold labels to train, validation and test by `split.shares` (60, 20 and 20 percent by default), so each split covers its own ground. Every pothole inside a training or test area has to be labelled, since an unlabelled pothole counts as background in training and as a false detection in scoring.

## Fine-tuning

`finetune` starts from a released checkpoint and trains the decoder with the backbone frozen, at a learning rate of 1e-4, reached by a linear warm-up and then held constant, and an effective batch of 32 windows, with the augmentations of the original training. Windows without potholes stay in as negatives, which is how look-alikes such as manholes can be taught as background. The fine-tuned weights are then blended halfway back towards the starting checkpoint (`finetune.blend`), following WiSE-FT ([Wortsman et al. 2022](https://arxiv.org/abs/2109.01903)), which in that work kept accuracy under distribution shift that plain fine-tuning lost. The blend is kept only when it scores a higher validation F2 than the starting checkpoint; otherwise the starting checkpoint is kept. `finetune` prints the kept model's validation scores, including the confidence threshold with the best F2, which `evaluate --threshold` then applies to the test areas.

## Scores

Boxes are matched one to one at IoU 0.25 with COCO evaluation. The reported score is F2, which weighs recall twice as much as precision, at a confidence threshold chosen on validation.

`pothole-detr train` runs the five-fold cross-validation over the dataset's road groups at the pinned revision in `config.yaml`. Each fold tests on one group, picks its epoch by mAP at IoU 0.25 and its threshold on the next group, and trains on the other three. The learning rate (5e-4) and weight decay (3e-4) come from a grid search scored on the Bihukot group, which is also the test group of the first fold. The published runs used an NVIDIA RTX 4090 Laptop GPU. GPU training is not bit-exact, so a rerun lands close to the published scores but not exactly on them.

The published run scored as follows on each fold's test group:

| Fold | Train groups | Validation group | Test group | Threshold | Precision | Recall | F2 | mAP at IoU 0.25 |
|---|---|---|---|---|---|---|---|---|
| 1 | Kudule and Baglung, Pokhara, Others | Kanthekhola | Bihukot | 0.22 | 0.42 | 0.76 | 0.652 | 0.657 |
| 2 | Bihukot, Pokhara, Others | Kudule and Baglung | Kanthekhola | 0.34 | 0.68 | 0.63 | 0.641 | 0.668 |
| 3 | Bihukot, Kanthekhola, Others | Pokhara | Kudule and Baglung | 0.35 | 0.49 | 0.67 | 0.621 | 0.627 |
| 4 | Bihukot, Kanthekhola, Kudule and Baglung | Others | Pokhara | 0.33 | 0.56 | 0.67 | 0.642 | 0.656 |
| 5 | Kanthekhola, Kudule and Baglung, Pokhara | Bihukot | Others | 0.31 | 0.61 | 0.73 | 0.705 | 0.731 |
| Mean | | | | | 0.55 | 0.69 | 0.652 | 0.668 |

The released model is fold 5, described on its [model card](https://huggingface.co/ashmeera/pothole-detr).

LightlyTrain sends usage events to PostHog (`lightly_train/_events/tracker.py`) unless the environment variable `LIGHTLY_TRAIN_EVENTS_DISABLED=1` is set.

## Development

```bash
just setup
just lint
just test
```

## Licence

The code is under [AGPL-3.0](LICENSE). The released weights hold DINOv3 weights under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) and decoder weights fine-tuned from LightlyTrain's COCO checkpoint; LightlyTrain writes its licence notice into every checkpoint and ONNX model it produces, offering AGPL-3.0 for open-source use and a commercial licence otherwise. The training data is CC BY 4.0.
