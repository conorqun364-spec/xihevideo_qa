import pytest

from index_yolo import create_inventory


def test_missing_annotation_is_not_a_negative(tmp_path):
    (tmp_path / "train/images").mkdir(parents=True)
    (tmp_path / "train/labels").mkdir()
    (tmp_path / "train/images/a.jpg").touch()
    with pytest.raises(ValueError, match="Missing label"):
        list(create_inventory(tmp_path, "dfire", "v1", "publisher", {}))


def test_publisher_test_cannot_be_reassigned(tmp_path):
    (tmp_path / "images/test").mkdir(parents=True)
    (tmp_path / "labels/test").mkdir(parents=True)
    (tmp_path / "images/test/a.jpg").touch()
    (tmp_path / "labels/test/a.txt").touch()
    with pytest.raises(ValueError, match="test"):
        list(create_inventory(tmp_path, "dfire", "v1", "publisher",
                              {"images/test/a.jpg": {"group_id": "c1", "split": "train"}}))
