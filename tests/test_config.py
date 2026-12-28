import pytest
from omegaconf.errors import ConfigKeyError, ValidationError

from pothole_detr.config import load, save


def test_override_changes_one_value_and_keeps_the_rest():
    config = load(overrides=["finetune.epochs=3"])
    assert (config.finetune.epochs, config.finetune.learning_rate) == (3, load().finetune.learning_rate)


def test_unknown_key_is_refused():
    with pytest.raises(ConfigKeyError):
        load(overrides=["finetune.epoch=3"])


def test_value_of_the_wrong_type_is_refused():
    with pytest.raises(ValidationError):
        load(overrides=["finetune.precision=fp8"])


def test_saved_config_loads_back_to_the_same_settings(tmp_path):
    config = load(overrides=["finetune.epochs=3"])
    save(config, tmp_path / "config.yaml")
    assert load(tmp_path / "config.yaml") == config


def test_stride_longer_than_the_window_is_refused():
    with pytest.raises(ValueError, match="stride"):
        load(overrides=["tiling.stride=2000"])


def test_run_file_layers_over_the_packaged_settings(tmp_path):
    run_file = tmp_path / "run.yaml"
    run_file.write_text("inputs:\n  labels: labels.geojson\n  areas: {train: train.geojson}\n")
    config = load(run_file)
    assert (config.inputs.labels, config.inputs.areas.train, config.inputs.areas.val) == (
        "labels.geojson",
        "train.geojson",
        None,
    )
    assert config.finetune == load().finetune


def test_override_beats_the_run_file(tmp_path):
    run_file = tmp_path / "run.yaml"
    run_file.write_text("inputs:\n  out: from_file\n")
    assert load(run_file, ["inputs.out=from_override"]).inputs.out == "from_override"
