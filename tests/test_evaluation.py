"""Tests cho Stack 03 - Evaluation, Error Analysis & ByteTrack Stabilization (Stack301 -> Stack305).

Unit test chạy không cần mô hình hay dataset thật. Test tích hợp (marker ``integration``) dựng
một checkpoint YOLOv11n 9 lớp chưa huấn luyện (từ yolo11n.yaml, không cần tải mạng) và một
dataset tổng hợp 64x64 để chạy thử toàn bộ pipeline đánh giá + phân tích lỗi + CLI trên CPU.
"""

import importlib.util
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest
import yaml

from src.vndcash import CLASS_NAMES
from src.vndcash.evaluation import (
    box_iou,
    build_confusion_matrix,
    extract_det_metrics,
    load_yolo_labels,
    match_detections,
    parse_yolo_label_line,
    plot_confusion_matrix,
    run_name_from_weights,
    summarize_latency,
    summarize_records,
)
from src.vndcash.inference.tracker import TemporalStabilizer
from src.vndcash.utils.config import load_yaml

NC = len(CLASS_NAMES)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _det(track_id, class_id, conf=0.9, bbox=(0, 0, 10, 10)):
    return {"bbox": list(bbox), "class_id": class_id, "class_name": CLASS_NAMES[class_id],
            "confidence": conf, "track_id": track_id}


# ----------------------------------------------------------------- tracker (Stack304)
def test_stabilizer_waits_for_min_votes():
    stab = TemporalStabilizer(window_size=5, min_votes=3)
    assert stab.update([_det(1, 3)]) == []
    assert stab.update([_det(1, 3)]) == []
    out = stab.update([_det(1, 3)])
    assert len(out) == 1
    assert out[0]["class_id"] == 3 and out[0]["class_name"] == "10000" and out[0]["votes"] == 3


def test_stabilizer_suppresses_single_frame_flicker():
    stab = TemporalStabilizer(window_size=5, min_votes=3)
    for _ in range(3):
        stab.update([_det(7, 6, conf=0.95)])
    out = stab.update([_det(7, 8, conf=0.99)])  # một khung hình nhầm 100000 -> 500000
    assert out[0]["class_id"] == 6
    assert out[0]["confidence"] == pytest.approx(0.95)
    assert out[0]["bbox"] == [0, 0, 10, 10]


def test_stabilizer_switches_label_after_majority_changes():
    stab = TemporalStabilizer(window_size=5, min_votes=3)
    for cls in (2, 2, 5, 5, 5):
        out = stab.update([_det(1, cls)])
    assert out[0]["class_id"] == 5 and out[0]["votes"] == 3


def test_stabilizer_window_expires_old_votes_and_tracks():
    stab = TemporalStabilizer(window_size=3, min_votes=2)
    stab.update([_det(1, 0)])
    stab.update([_det(1, 0)])
    assert stab.active_track_ids == [1]
    for _ in range(3):
        stab.update([])
    assert stab.active_track_ids == []
    assert stab.update([_det(1, 0)]) == []  # lịch sử cũ đã hết hạn


def test_stabilizer_requires_presence_inside_window():
    stab = TemporalStabilizer(window_size=5, min_votes=3)
    for frame in range(5):
        out = stab.update([_det(1, 4)] if frame in (0, 4) else [])
    assert out == []  # chỉ 2/5 khung hình -> chưa đủ ổn định


def test_stabilizer_tie_break_by_confidence_sum():
    stab = TemporalStabilizer(window_size=4, min_votes=2)
    for cls, conf in ((1, 0.81), (2, 0.99), (1, 0.82), (2, 0.98)):
        out = stab.update([_det(1, cls, conf)])
    assert out[0]["class_id"] == 2


def test_stabilizer_handles_multiple_tracks_and_untracked():
    stab = TemporalStabilizer(window_size=5, min_votes=2)
    stab.update([_det(1, 0), _det(2, 8)])
    out = stab.update([_det(1, 0), _det(2, 8), _det(None, 4)])
    assert sorted(d["track_id"] for d in out if d["track_id"] is not None) == [1, 2]
    untracked = [d for d in out if d["track_id"] is None]
    assert len(untracked) == 1 and untracked[0]["class_id"] == 4 and untracked[0]["votes"] == 1


def test_stabilizer_does_not_mutate_input():
    stab = TemporalStabilizer(window_size=2, min_votes=1)
    det = _det(1, 3)
    stab.update([det])
    assert "votes" not in det


def test_stabilizer_reset_and_none_input():
    stab = TemporalStabilizer(window_size=2, min_votes=1)
    stab.update([_det(1, 3)])
    stab.reset()
    assert stab.active_track_ids == [] and stab.frame_index == -1
    assert stab.update(None) == []


@pytest.mark.parametrize("window, votes", [(0, 1), (5, 0), (5, 6), (5.0, 3), (True, 1)])
def test_stabilizer_rejects_bad_params(window, votes):
    with pytest.raises(ValueError):
        TemporalStabilizer(window_size=window, min_votes=votes)


def test_stabilizer_from_inference_config():
    config = load_yaml(PROJECT_ROOT / "configs" / "inference.yaml")
    stab = TemporalStabilizer.from_config(config)
    assert (stab.window_size, stab.min_votes) == (config["tracking"]["window_size"],
                                                  config["tracking"]["min_votes"])


# ----------------------------------------------------------------- đọc nhãn & so khớp (Stack303)
def test_parse_bbox_and_polygon_lines():
    cls, box = parse_yolo_label_line("3 0.5 0.5 0.4 0.2")
    assert cls == 3 and box == pytest.approx((0.3, 0.4, 0.7, 0.6))
    cls, box = parse_yolo_label_line("8 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6")
    assert cls == 8 and box == pytest.approx((0.1, 0.2, 0.5, 0.6))
    _, box = parse_yolo_label_line("0 0.95 0.5 0.2 0.2")
    assert box[2] == 1.0  # cắt về [0, 1]


@pytest.mark.parametrize("line", ["1 0.5 0.5", "1 0.1 0.2 0.3 0.4 0.5", "x 0.5 0.5 0.1 0.1"])
def test_parse_rejects_malformed_lines(line):
    with pytest.raises(ValueError):
        parse_yolo_label_line(line)


def test_load_yolo_labels_pixels_and_missing_file(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("2 0.5 0.5 0.5 0.5\n\n4 0 0 0.5 0 0.5 0.5\n", encoding="utf-8")
    boxes, classes = load_yolo_labels(label, width=200, height=100)
    assert classes.tolist() == [2, 4]
    np.testing.assert_allclose(boxes, [[50, 25, 150, 75], [0, 0, 100, 50]])
    boxes, classes = load_yolo_labels(tmp_path / "none.txt", 10, 10)
    assert boxes.shape == (0, 4) and classes.shape == (0,)


def test_box_iou_values():
    ious = box_iou(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]))
    assert ious[0].tolist() == pytest.approx([1.0, 1 / 3, 0.0])
    assert box_iou(np.zeros((0, 4)), np.array([[0, 0, 1, 1]])).shape == (0, 1)


def test_match_detections_all_outcomes():
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]])
    gt_cls = [0, 3, 6]
    pred = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [100, 100, 110, 110]])
    pred_cls = [0, 4, 8]
    recs = match_detections(gt, gt_cls, pred, pred_cls, [0.9, 0.85, 0.95])
    by_type = {r["type"]: r for r in recs}
    assert sorted(by_type) == ["false_positive", "missed", "tp", "wrong_class"]
    assert by_type["wrong_class"]["gt_class"] == 3 and by_type["wrong_class"]["pred_class"] == 4
    assert by_type["missed"]["gt_class"] == 6
    assert by_type["false_positive"]["pred_class"] == 8


def test_match_detections_duplicate_prediction_is_false_positive():
    gt = np.array([[0, 0, 10, 10]])
    pred = np.array([[0, 0, 10, 10], [0, 0, 10, 9]])
    recs = match_detections(gt, [5], pred, [5, 5], [0.8, 0.95])
    assert sorted(r["type"] for r in recs) == ["false_positive", "tp"]
    tp = next(r for r in recs if r["type"] == "tp")
    assert tp["pred_index"] == 1  # dự đoán confidence cao hơn được ghép trước


def test_match_detections_low_iou_counts_as_fp_and_missed():
    recs = match_detections(np.array([[0, 0, 10, 10]]), [1], np.array([[8, 8, 20, 20]]), [1], [0.9])
    assert sorted(r["type"] for r in recs) == ["false_positive", "missed"]


def test_confusion_matrix_and_summary():
    recs = [
        {"type": "tp", "gt_class": 0, "pred_class": 0},
        {"type": "wrong_class", "gt_class": 3, "pred_class": 4},
        {"type": "false_positive", "gt_class": None, "pred_class": 8},
        {"type": "missed", "gt_class": 6, "pred_class": None},
    ]
    cm = build_confusion_matrix(recs)
    assert cm.shape == (NC + 1, NC + 1) and cm.sum() == 4
    assert cm[0, 0] == 1 and cm[3, 4] == 1 and cm[NC, 8] == 1 and cm[6, NC] == 1

    summary = summarize_records(recs)
    assert summary["totals"] == {"tp": 1, "wrong_class": 1, "false_positive": 1, "missed": 1}
    assert summary["num_gt"] == 3 and summary["num_pred"] == 3
    assert summary["precision"] == pytest.approx(0.3333) and summary["recall"] == pytest.approx(0.3333)
    assert summary["per_class"]["10000"]["error_rate"] == 1.0
    assert summary["per_class"]["500000"]["false_positive"] == 1


def test_plot_confusion_matrix_writes_png(tmp_path):
    cm = np.eye(NC + 1, dtype=int) * 5
    cm[3, 4] = 2
    out = plot_confusion_matrix(cm, tmp_path / "cm.png")
    assert out.is_file() and out.stat().st_size > 0


# ----------------------------------------------------------------- metrics (Stack302)
def test_summarize_latency():
    stats = summarize_latency([100, 100, 100, 200])
    assert stats["latency_ms_mean"] == 125.0 and stats["fps"] == 8.0
    assert stats["latency_ms_median"] == 100.0 and stats["latency_runs"] == 4
    with pytest.raises(ValueError):
        summarize_latency([])


def test_extract_det_metrics_from_fake_ultralytics_object():
    class Box:
        map50, map, mp, mr = 0.99, 0.93, 0.98, 0.97
        ap_class_index = [0, 3]

        def class_result(self, i):
            return [(0.9, 0.8, 0.95, 0.85), (0.7, 0.6, 0.75, 0.65)][i]

    class Metrics:
        box = Box()

    out = extract_det_metrics(Metrics())
    assert out["map50"] == 0.99 and out["map50_95"] == 0.93
    assert out["precision"] == 0.98 and out["recall"] == 0.97
    assert list(out["per_class"]) == ["1000", "10000"]
    assert out["per_class"]["10000"] == {"precision": 0.7, "recall": 0.6, "map50": 0.75, "map50_95": 0.65}


def test_run_name_from_weights():
    assert run_name_from_weights("artifacts/runs/yolo11s_vndcash/weights/best.pt") == "yolo11s_vndcash"
    assert run_name_from_weights("models/custom.pt") == "custom"


# ----------------------------------------------------------------- CLI (Stack305)
def test_evaluate_cli_missing_weights_exits(tmp_path):
    cli = _load_script("evaluate")
    with pytest.raises(SystemExit):
        cli.main(["--weights", str(tmp_path / "none.pt")])


def test_evaluate_cli_defaults():
    args = _load_script("evaluate").parse_args([])
    assert args.split == "test" and args.device == "cpu" and args.conf == 0.50
    assert args.weights == ["artifacts/runs/yolo11s_vnd_merged/weights/best.pt"]


def test_write_comparison_markdown(tmp_path):
    cli = _load_script("evaluate")
    results = [{"run_name": "yolo11n_vndcash", "map50": 0.99, "map50_95": 0.93, "precision": 0.98,
                "recall": 0.97, "latency_ms_mean": 110.0, "fps": 9.09},
               {"run_name": "yolo11s_vndcash", "map50": 0.98, "map50_95": 0.92, "precision": 0.97,
                "recall": 0.96}]
    md = cli.write_comparison(results, tmp_path).read_text(encoding="utf-8")
    assert "| yolo11n_vndcash | 0.99 | 0.93 | 0.98 | 0.97 | 110.0 | 9.09 |" in md
    assert "| yolo11s_vndcash | 0.98 | 0.92 | 0.97 | 0.96 | — | — |" in md
    assert (tmp_path / "model_comparison.csv").is_file()


# ----------------------------------------------------------------- tích hợp
@pytest.fixture()
def tiny_eval_setup(tmp_path):
    """Dataset 64x64 (train/val/test, nhãn bbox + polygon) và checkpoint 9 lớp chưa huấn luyện."""
    from PIL import Image
    from ultralytics import YOLO

    root = tmp_path / "yolo_dataset"
    rng = np.random.default_rng(0)
    for split, count in (("train", 2), ("val", 2), ("test", 3)):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(count):
            img = np.full((64, 64, 3), 30, dtype=np.uint8)
            img[16:48, 8:56] = rng.integers(100, 255, size=3, dtype=np.uint8)
            Image.fromarray(img).save(root / "images" / split / f"{split}_{i}.jpg")
            line = (f"{i % NC} 0.5 0.5 0.75 0.5" if i % 2 == 0
                    else f"{i % NC} 0.125 0.25 0.875 0.25 0.875 0.75 0.125 0.75")
            (root / "labels" / split / f"{split}_{i}.txt").write_text(line + "\n", encoding="utf-8")

    data_yaml = tmp_path / "configs" / "dataset.yaml"
    data_yaml.parent.mkdir()
    data_yaml.write_text(yaml.safe_dump({
        "path": "../yolo_dataset", "train": "images/train", "val": "images/val", "test": "images/test",
        "nc": NC, "names": dict(enumerate(CLASS_NAMES)),
    }), encoding="utf-8")

    model = YOLO("yolo11n.yaml")
    model.model.names = dict(enumerate(CLASS_NAMES))
    model.model.nc = NC
    weights = tmp_path / "runs" / "tiny_vndcash" / "weights" / "best.pt"
    weights.parent.mkdir(parents=True)
    model.save(weights)
    return {"root": root, "data_yaml": data_yaml, "weights": weights, "out": tmp_path / "reports"}


@pytest.mark.integration
def test_evaluate_cli_end_to_end(tiny_eval_setup):
    s = tiny_eval_setup
    cli = _load_script("evaluate")
    results = cli.main(["--weights", str(s["weights"]), "--data", str(s["data_yaml"]), "--imgsz", "64",
                        "--batch", "2", "--latency-images", "3", "--output", str(s["out"]),
                        "--error-analysis", "--conf", "0.001", "--no-plots"])
    result = results[0]
    assert result["run_name"] == "tiny_vndcash" and result["split"] == "test"
    for key in ("map50", "map50_95", "precision", "recall", "latency_ms_mean", "fps"):
        assert key in result
    assert result["latency_runs"] == 3

    run_dir = s["out"] / "tiny_vndcash"
    saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved["map50"] == result["map50"]
    for name in ("error_cases.csv", "per_image.csv", "confusion_matrix.csv", "confusion_matrix.png",
                 "error_summary.json"):
        assert (run_dir / "errors" / name).is_file(), name
    summary = result["error_analysis"]
    assert summary["num_images"] == 3 and summary["num_gt"] == 3

    import pandas as pd

    per_image = pd.read_csv(run_dir / "errors" / "per_image.csv")
    for rel in per_image["error_image"].dropna():
        assert not Path(rel).is_absolute() and (run_dir / "errors" / rel).is_file()
    assert (s["out"] / "model_comparison.md").is_file()
