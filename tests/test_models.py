"""Unit tests cho Stack 02 - YOLOv11 Model Factory (Stack201, Stack202)."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from src.vndcash.models import (
    NUM_CLASSES,
    PRETRAINED_WEIGHTS,
    create_yolo_detector,
    load_vndcash_detector,
    resolve_weights,
)


def test_package_exports_and_constants():
    assert NUM_CLASSES == 9
    assert {"yolo11n.pt", "yolo11s.pt"} <= PRETRAINED_WEIGHTS


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_resolve_weights_rejects_empty(bad):
    with pytest.raises(ValueError):
        resolve_weights(bad)


@pytest.mark.parametrize("bad", ["yolo11n.yaml", "model.onnx", "best"])
def test_resolve_weights_rejects_non_pt(bad):
    with pytest.raises(ValueError):
        resolve_weights(bad)


def test_resolve_weights_keeps_pretrained_name(tmp_path, monkeypatch):
    # không có file cục bộ (cả thư mục hiện tại lẫn gốc dự án) -> giữ tên để Ultralytics tự tải
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.vndcash.models.detector_factory.PROJECT_ROOT", tmp_path)
    assert resolve_weights("yolo11s.pt") == "yolo11s.pt"


def test_resolve_weights_missing_checkpoint_raises():
    with pytest.raises(FileNotFoundError, match="best.pt"):
        resolve_weights("artifacts/runs/khong_ton_tai/weights/best.pt")


def test_resolve_weights_returns_absolute_existing_path(tmp_path):
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"x")
    assert resolve_weights(str(ckpt)) == ckpt.resolve()


def test_unknown_model_name_is_not_downloaded():
    with pytest.raises(FileNotFoundError):
        resolve_weights("yolo99z.pt")


@pytest.mark.integration
def test_create_yolo_detector_pretrained_nano():
    model = create_yolo_detector("yolo11n.pt")
    assert model.task == "detect"
    assert len(model.names) == 80  # COCO pretrained trước khi fine-tune


@pytest.mark.integration
def test_load_vndcash_detector_rejects_wrong_num_classes():
    with pytest.raises(ValueError, match="9 lớp"):
        load_vndcash_detector("yolo11n.pt")


@pytest.mark.integration
def test_load_vndcash_detector_checks_class_order(tmp_path):
    from ultralytics import YOLO
    from src.vndcash import CLASS_NAMES

    model = YOLO("yolo11n.yaml")  # kiến trúc rỗng, đặt 9 lớp sai thứ tự
    model.model.names = {i: n for i, n in enumerate(reversed(CLASS_NAMES))}
    ckpt = tmp_path / "wrong_order.pt"
    model.save(ckpt)
    with pytest.raises(ValueError, match="thứ tự"):
        load_vndcash_detector(ckpt)
