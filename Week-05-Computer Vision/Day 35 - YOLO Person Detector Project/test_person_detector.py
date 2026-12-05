"""Fast offline tests for the data + error-analysis helpers (no training, no download)."""
from PIL import Image

from person_detector import build_person_dataset, iou, match, person_lines, yolo_to_xyxy


def test_person_lines_keeps_only_people_as_class_0():
    text = "0 0.5 0.5 0.2 0.4\n2 0.1 0.1 0.1 0.1\n0 0.3 0.3 0.1 0.2\n"
    assert person_lines(text) == ["0 0.5 0.5 0.2 0.4", "0 0.3 0.3 0.1 0.2"]
    assert person_lines("1 0.5 0.5 0.2 0.4", person_class=1) == ["0 0.5 0.5 0.2 0.4"]


def test_iou_and_yolo_conversion():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9
    assert yolo_to_xyxy("0 0.5 0.5 0.5 0.5", 100, 200) == [25.0, 50.0, 75.0, 150.0]


def test_match_counts_tp_fp_fn():
    gts = [[0, 0, 10, 10], [50, 50, 60, 60]]
    preds = [(0.9, [0, 0, 10, 10]),        # TP
             (0.8, [1, 1, 10, 10]),        # duplicate of the same person -> FP
             (0.7, [100, 100, 110, 110])]  # nothing there -> FP
    assert match(preds, gts) == (1, 2, 1)  # second person missed -> FN


def test_build_dataset_split_is_clean_and_repeatable(tmp_path):
    src = tmp_path / "src"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir()
    for i in range(20):
        Image.new("RGB", (32, 32)).save(src / "images" / f"{i:02d}.jpg")
        label = "0 0.5 0.5 0.2 0.4" if i % 2 == 0 else "3 0.5 0.5 0.2 0.4"   # odd ones: no person
        (src / "labels" / f"{i:02d}.txt").write_text(label)

    a = build_person_dataset(src, tmp_path / "a", keep_negatives=1.0)
    names = lambda root, split: {p.name for p in (root / "images" / split).glob("*.jpg")}
    assert a["train"]["images"] + a["val"]["images"] == 20
    assert not names(tmp_path / "a", "train") & names(tmp_path / "a", "val")
    assert a["train"]["people"] + a["val"]["people"] == 10
    assert (tmp_path / "a" / "data.yaml").read_text().count("person") == 1

    build_person_dataset(src, tmp_path / "b", keep_negatives=1.0)            # same seed -> same split
    assert names(tmp_path / "a", "val") == names(tmp_path / "b", "val")
