import pytest

pytest.importorskip("lightly_train")

from pothole_detr.train import fold_groups

GROUPS = ["Bihukot", "Kanthekhola", "Kudule and Baglung", "Pokhara", "Others"]


@pytest.mark.parametrize("index", range(len(GROUPS)))
def test_each_fold_uses_every_group_once_and_tests_on_its_own_group(index):
    splits = fold_groups(GROUPS, index)
    used = splits["train"] + splits["val"] + splits["test"]
    assert sorted(used) == sorted(GROUPS)
    assert splits["test"] == [GROUPS[index]]
    assert splits["val"] == [GROUPS[(index + 1) % len(GROUPS)]]


@pytest.mark.parametrize("item", ["../outside", "", "a/b"])
def test_extract_chips_refuses_names_that_leave_the_images_folder(tmp_path, item):
    import pandas as pd

    from pothole_detr.train import extract_chips

    parquet = tmp_path / "parquet"
    parquet.mkdir()
    rows = {"item_id": [item], "chip_id": ["chip"], "image": [{"bytes": b"jpg"}]}
    pd.DataFrame(rows).to_parquet(parquet / "part.parquet")
    with pytest.raises(ValueError, match="unsafe chip name"):
        extract_chips(parquet, tmp_path / "images")
    assert not (tmp_path / "outside").exists()
