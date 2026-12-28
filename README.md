# pothole-detr

Finds potholes in drone orthophotos taken straight down, and returns one box per pothole as GeoJSON.

The model is LT-DETR from [LightlyTrain](https://github.com/lightly-ai/lightly-train) 0.18.2 (a frozen DINOv3 ConvNeXt-Tiny backbone with an RT-DETRv2 decoder), trained on [Road surface damage in Nepal](https://huggingface.co/datasets/ashmeera/roadsurfacenepal). The weights are on [Hugging Face](https://huggingface.co/ashmeera/pothole-detr).

## Installation

```bash
uv add "pothole-detr @ git+https://github.com/Ashmeeradahal/pothole-detr"
uv add "pothole-detr[train] @ git+https://github.com/Ashmeeradahal/pothole-detr"
```

The first line is enough for prediction. The `train` extra adds PyTorch and LightlyTrain for fine-tuning, scoring and training.

## Usage

```bash
pothole-detr predict model.onnx orthophoto.tif --threshold 0.307 --out potholes.geojson
```

0.307 is the released model's threshold. Orthophotos must be 8-bit RGB at 5.6 cm per pixel or finer. Large orthophotos are read in 150 m blocks, so memory use stays flat.

To fine-tune on your own area, draw one polygon per pothole (GeoJSON, EPSG:4326). Label every pothole inside the area, since one left out counts as background. Then split the ground into blocks, fine-tune and score:

```bash
pothole-detr split labels.geojson --out areas

pothole-detr finetune checkpoint.pt \
  --imagery orthophoto.tif \
  --labels labels.geojson \
  --train-areas areas/train.geojson \
  --val-areas areas/val.geojson \
  --out run

pothole-detr evaluate run/run/blended.pt \
  --imagery orthophoto.tif \
  --labels labels.geojson \
  --areas areas/test.geojson \
  --threshold 0.307 \
  --out scores
```

`finetune` prints the path of the model it kept; pass that path to `evaluate`. `pothole-detr --help` lists all commands (`predict`, `split`, `finetune`, `evaluate`, `export`, `train`), and `pothole-detr <command> --help` their options.

Settings are in [`config.yaml`](src/pothole_detr/config.yaml). Change one with `--set`, for example `--set finetune.epochs=10`, or pass your own file with `--config`.

## Scores

The main score is F2, which counts recall twice as much as precision. A box counts as found when it overlaps a label by IoU 0.25 or more, and the threshold is chosen on validation.

`pothole-detr train` runs a five-fold spatial cross-validation over five road groups, at least 3 km apart. Each fold tests on one whole group, picks its epoch and threshold on the next, and trains on the other three. In `config.yaml` (`dataset.groups`), Pokhara is Chauthe and Dobilla, and Tatopani with the Pokhara Baglung Highway is named `Others`. The learning rate and weight decay come from a grid search scored on Bihukot, the first fold's test group. GPU training is not bit-exact, so a rerun lands close to these scores:

| Fold | Train groups | Validation group | Test group | Threshold | Precision | Recall | F2 | mAP at IoU 0.25 |
|---|---|---|---|---|---|---|---|---|
| 1 | Kudule and Baglung; Pokhara; Tatopani and Pokhara Baglung Highway | Kanthekhola | Bihukot | 0.22 | 0.42 | 0.76 | 0.652 | 0.657 |
| 2 | Bihukot; Pokhara; Tatopani and Pokhara Baglung Highway | Kudule and Baglung | Kanthekhola | 0.34 | 0.68 | 0.63 | 0.641 | 0.668 |
| 3 | Bihukot; Kanthekhola; Tatopani and Pokhara Baglung Highway | Pokhara | Kudule and Baglung | 0.35 | 0.49 | 0.67 | 0.621 | 0.627 |
| 4 | Bihukot; Kanthekhola; Kudule and Baglung | Tatopani and Pokhara Baglung Highway | Pokhara | 0.33 | 0.56 | 0.67 | 0.642 | 0.656 |
| 5 | Kanthekhola; Kudule and Baglung; Pokhara | Bihukot | Tatopani and Pokhara Baglung Highway | 0.31 | 0.61 | 0.73 | 0.705 | 0.731 |
| Mean | | | | | 0.55 | 0.69 | 0.652 | 0.668 |

The released model is fold 5, described on its [model card](https://huggingface.co/ashmeera/pothole-detr). On a 450 m x 180 m window of Tatopani it finds 13 of 14 potholes (F2 0.774):

![Orthophoto crops from Tatopani: four potholes found, one missed and three false alarms, with every label (white) and prediction (dashed) in each crop drawn](docs/img/base_predictions_tatopani.png)

## Fine-tuning

`finetune` trains the decoder of a released checkpoint, with the backbone frozen. It then blends the tuned weights halfway back to the start, following WiSE-FT ([Wortsman et al. 2022](https://arxiv.org/abs/2109.01903)), and keeps the blend only if it beats the starting checkpoint on validation F2.

As a test, the released model was fine-tuned on one road, the Pokhara Baglung Highway, and scored on three areas:

- **Pokhara Baglung Highway test blocks** (22 potholes): the gain on the fine-tuned road. Training used 16 other blocks of 100 m (45 potholes), and validation 6 (11).
- **Tatopani** (14 potholes): a road neither model has seen.
- **Bihukot part 1** (134 potholes): the base model's validation road. It picked the base model's epoch and threshold, and fine-tuning never saw it.

The blocks come from `pothole-detr split` with default settings, run on the Pokhara Baglung Highway and Tatopani labels together, with the Tatopani blocks set aside. Both fine-tuned rows come from one run with the default settings in `config.yaml` (learning rate 1e-4, 20 epochs, batch 32). The blend mixes the tuned model 50/50 with the base.

F2 / mAP, at threshold 0.307 and IoU 0.25:

| Model | Pokhara Baglung Highway, test blocks | Tatopani, unseen | Bihukot part 1, base validation |
|---|---|---|---|
| Base | 0.724 / 0.757 | 0.690 / 0.795 | 0.551 / 0.559 |
| Plain fine-tune | 0.791 / 0.895 | 0.781 / 0.833 | 0.547 / 0.545 |
| WiSE-FT blend | 0.829 / 0.886 | 0.827 / 0.885 | 0.569 / 0.583 |

![F2 on the Pokhara Baglung Highway test blocks, Tatopani and Bihukot part 1 after fine-tuning on 4, 8 or 16 Pokhara Baglung Highway blocks, plain and blended, against the base model](docs/img/finetune_unseen_scores.png)

At learning rate 1e-4, with 4, 8 or 16 training blocks, plain fine-tuning fell below the base model on Tatopani and Bihukot part 1 in three of six cases, and the blend once, by 0.002.

The labels and blocks are in [`docs/finetune_test`](docs/finetune_test), and the orthophoto is on OpenAerialMap. To rerun the 16-block test:

```bash
hf download ashmeera/pothole-detr checkpoint.pt \
  --revision e00c8490dfd14e889589eb12fe480f88dea52d10 --local-dir released
curl -o pbh.tif https://oin-hotosm-prod.s3.us-east-1.amazonaws.com/u-aafd6af1719f1fe7/b82d6b73-e961-44fd-80b3-1b5d0b05d259/cog-odm_orthophoto.tif

DATA=docs/finetune_test

pothole-detr finetune released/checkpoint.pt \
  --imagery pbh.tif \
  --labels $DATA/pokhara_baglung_highway_labels.geojson \
  --train-areas $DATA/pokhara_baglung_highway_train.geojson \
  --val-areas $DATA/pokhara_baglung_highway_val.geojson \
  --out run

pothole-detr evaluate run/run/blended.pt \
  --imagery pbh.tif \
  --labels $DATA/pokhara_baglung_highway_labels.geojson \
  --areas $DATA/pokhara_baglung_highway_test.geojson \
  --threshold 0.307 \
  --out scores
```

`run/run/blended.pt` gives the blend row and `run/run/exported_models/exported_best.pt` the plain row. For the 4- and 8-block points, use `pokhara_baglung_highway_train_4.geojson` or `_train_8.geojson` as `--train-areas`.

## Development

```bash
just setup
just lint
just test
```

LightlyTrain sends usage events to PostHog unless `LIGHTLY_TRAIN_EVENTS_DISABLED=1` is set.

## Licence

The code is under [AGPL-3.0](LICENSE). The released weights hold DINOv3 weights under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) and decoder weights fine-tuned from LightlyTrain's COCO checkpoint; LightlyTrain writes its licence notice into every checkpoint and ONNX model it produces, offering AGPL-3.0 for open-source use and a commercial licence otherwise. The training data is CC BY 4.0.
