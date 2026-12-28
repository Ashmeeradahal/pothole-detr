import sys
from pathlib import Path

import pytest

from pothole_detr.cli import main


@pytest.mark.parametrize("command", ["finetune", "evaluate"])
def test_command_without_inputs_stops_and_names_the_missing_key(monkeypatch, capsys, command):
    monkeypatch.setattr(sys, "argv", ["pothole-detr", command])
    with pytest.raises(SystemExit):
        main()
    assert "inputs.out" in capsys.readouterr().err


def test_finetune_without_a_checkpoint_stops_before_reading_imagery(monkeypatch, capsys, tmp_path):
    settings = [f"inputs.out={tmp_path}", "inputs.imagery=[missing.tif]", "inputs.labels=missing.geojson"]
    settings += ["inputs.areas.train=missing.geojson", "inputs.areas.val=missing.geojson"]
    monkeypatch.setattr(sys, "argv", ["pothole-detr", "finetune", *(f"--set={item}" for item in settings)])
    with pytest.raises(SystemExit):
        main()
    assert "inputs.checkpoint" in capsys.readouterr().err


def test_evaluate_scores_the_model_finetune_kept(monkeypatch, tmp_path):
    from pothole_detr import cli
    from pothole_detr import finetune as tuning

    kept = tmp_path / "out" / "run" / "blended.pt"
    scored = []
    monkeypatch.setattr(cli, "read_areas", lambda *arguments: [])
    monkeypatch.setattr(tuning, "write_coco", lambda sources, folder, *rest: folder / "annotations.json")
    monkeypatch.setattr(tuning, "finetune", lambda *arguments: kept)
    monkeypatch.setattr(
        tuning, "evaluate", lambda model, *rest, **options: scored.append(Path(model)) or tuning.Scores(0, 0, 0, 0, 0)
    )
    settings = [f"inputs.out={tmp_path / 'out'}", "inputs.imagery=[o.tif]", "inputs.labels=l.geojson"]
    settings += ["inputs.checkpoint=base.pt", "inputs.areas.train=t.geojson", "inputs.areas.val=v.geojson"]
    settings += ["inputs.areas.test=s.geojson"]
    for command in ["finetune", "evaluate"]:
        monkeypatch.setattr(sys, "argv", ["pothole-detr", command, *(f"--set={item}" for item in settings)])
        main()
    assert (tmp_path / "out" / "model.pt").resolve() == kept.resolve()
    assert scored[-1] == tmp_path / "out" / "model.pt"


def test_finetune_into_a_used_output_folder_stops_before_training(monkeypatch, tmp_path):
    from pothole_detr import finetune as tuning

    (tmp_path / "config.yaml").write_text("")
    monkeypatch.setattr(tuning, "finetune", lambda *arguments: pytest.fail("training started"))
    settings = [f"inputs.out={tmp_path}", "inputs.imagery=[o.tif]", "inputs.checkpoint=base.pt"]
    monkeypatch.setattr(sys, "argv", ["pothole-detr", "finetune", *(f"--set={item}" for item in settings)])
    with pytest.raises(FileExistsError):
        main()
