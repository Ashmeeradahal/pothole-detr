"""Typed settings read from `config.yaml` with OmegaConf; the packaged file holds the released model's values."""

from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

from omegaconf import OmegaConf

from pothole_detr.data import Tiling

PACKAGED_CONFIG = Path(str(files("pothole_detr") / "config.yaml"))


@dataclass(frozen=True)
class Evaluation:
    match_iou: float
    min_visible: float
    threshold: float
    overlap_iou: float | None


@dataclass(frozen=True)
class Training:
    epochs: int
    learning_rate: float
    weight_decay: float
    batch_size: int
    accumulation: int
    seed: int
    precision: Literal["bf16-mixed", "16-mixed", "32-true"]
    scheduler: Literal["linear", "flat-cosine"]
    num_workers: int | Literal["auto"]


@dataclass(frozen=True)
class CrossValidation(Training):
    model: str


@dataclass(frozen=True)
class FineTuning(Training):
    blend: float


@dataclass(frozen=True)
class Split:
    block: float
    shares: dict[str, float]
    seed: int


@dataclass(frozen=True)
class Dataset:
    name: str
    revision: str
    category: int
    groups: dict[str, list[str]]


@dataclass(frozen=True)
class Weights:
    repo: str
    revision: str


@dataclass(frozen=True)
class Areas:
    train: str | None
    val: str | None
    test: str | None


@dataclass(frozen=True)
class Inputs:
    checkpoint: str | None
    imagery: list[str]
    labels: str | None
    areas: Areas
    out: str | None


@dataclass(frozen=True)
class Config:
    tiling: Tiling
    evaluation: Evaluation
    augmentation: dict[str, Any]
    train: CrossValidation
    finetune: FineTuning
    split: Split
    dataset: Dataset
    weights: Weights
    inputs: Inputs


def load(path: Path | None = None, overrides: Sequence[str] = ()) -> Config:
    """The packaged settings, the YAML file at `path` over them, then overrides such as `finetune.epochs=10`.

    Mappings are merged key by key, so a file cannot remove a key the packaged settings hold; lists are replaced.
    """
    layers = [OmegaConf.load(PACKAGED_CONFIG)] + ([OmegaConf.load(path)] if path else [])
    merged = OmegaConf.merge(OmegaConf.structured(Config), *layers, OmegaConf.from_dotlist(list(overrides)))
    return OmegaConf.to_object(merged)  # ty: ignore[invalid-explicit-return]  # to_object returns the structured class


def save(config: Config, path: Path) -> None:
    """Write the settings as YAML; refuses to replace an existing file."""
    if path.exists():
        raise FileExistsError(f"{path} exists")
    path.write_text(OmegaConf.to_yaml(OmegaConf.structured(config)))


def released_file(weights: Weights, name: str) -> Path:
    """Local path of a released file at the pinned revision, downloaded once into the Hugging Face cache."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(weights.repo, name, revision=weights.revision))
