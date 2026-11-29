"""Tests cho Stack 02 - Training Engine & CLI (Stack203 -> Stack206).

Test tích hợp huấn luyện 1 epoch trên bộ dữ liệu tổng hợp 4 ảnh 64x64 (CPU, ~30 giây)
rồi xuất ONNX, không cần dataset thật.
"""

import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json

import numpy as np
import pytest
import yaml

from src.vndcash import CLASS_NAMES
from src.vndcash.training import (
    build_train_args,
    resolve_dataset_yaml,
    train_yolo_model,
    validate_config,
)
from src.vndcash.utils.config import load_yaml


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_config(data_yaml, project, **training):
    return {
        "model": {"weights": "yolo11n.pt", "run_name": "test_run"},
        "training": {"data_yaml": str(data_yaml), "epochs": 1, "imgsz": 64,
                     "project": str(project), **training},
    }


@pytest.fixture()
def tiny_dataset(tmp_path):
    """Dataset YOLO tổng hợp: 4 ảnh train + 2 ảnh val, mỗi ảnh 1 hình chữ nhật màu."""
    from PIL import Image

    root = tmp_path / "yolo_dataset"
    rng = np.random.default_rng(0)
    for split, count in (("train", 4), ("val", 2)):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(count):
            img = np.full((64, 64, 3), 30, dtype=np.uint8)
            img[16:48, 8:56] = rng.integers(100, 255, size=3, dtype=np.uint8)
            Image.fromarray(img).save(root / "images" / split / f"{split}_{i}.jpg")
            (root / "labels" / split / f"{split}_{i}.txt").write_text(
                f"{i % len(CLASS_NAMES)} 0.5 0.5 0.75 0.5\n", encoding="utf-8")

    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    data_yaml = configs_dir / "dataset.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": "../yolo_dataset", "train": "images/train", "val": "images/val",
        "nc": len(CLASS_NAMES), "names": dict(enumerate(CLASS_NAMES)),
    }), encoding="utf-8")
    return data_yaml


# ----------------------------------------------------------------- cấu hình
@pytest.mark.parametrize("name", ["yolo11n.yaml", "yolo11s.yaml"])
def test_project_configs_are_valid(name):
    config = load_yaml(PROJECT_ROOT / "configs" / name)
    validate_config(config)
    assert config["model"]["run_name"] == name.replace(".yaml", "_vndcash")


@pytest.mark.parametrize("mutate, message", [
    (lambda c: c.pop("model"), "model"),
    (lambda c: c["training"].pop("data_yaml"), "data_yaml"),
    (lambda c: c["training"].update(epochs=0), "epochs"),
    (lambda c: c["training"].update(imgsz="640"), "imgsz"),
])
def test_validate_config_rejects_bad_config(tmp_path, mutate, message):
    config = _make_config("x.yaml", tmp_path)
    mutate(config)
    with pytest.raises(ValueError, match=message):
        validate_config(config)


def test_build_train_args_maps_and_overrides(tmp_path):
    config = _make_config("x.yaml", tmp_path, batch=16, optimizer="AdamW", lr0=0.001)
    args = build_train_args(config, tmp_path / "d.yaml", {"epochs": 3, "device": None})
    assert args["data"] == str(tmp_path / "d.yaml")
    assert args["name"] == "test_run"
    assert args["project"] == str(tmp_path)
    assert args["epochs"] == 3            # CLI ghi đè
    assert "device" not in args           # None bị bỏ qua
    assert args["optimizer"] == "AdamW" and args["exist_ok"] is True
    assert "data_yaml" not in args
    assert config["training"]["epochs"] == 1  # không làm thay đổi cấu hình gốc


# ----------------------------------------------------------------- dataset yaml
def test_resolve_dataset_yaml_relative_to_yaml_file(tiny_dataset, tmp_path):
    out = resolve_dataset_yaml(tiny_dataset, tmp_path / "out" / "data.yaml")
    resolved = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert Path(resolved["path"]) == (tmp_path / "yolo_dataset").resolve()
    assert resolved["names"][0] == "1000"


def test_resolve_dataset_yaml_empty_split_hints_stack01(tiny_dataset, tmp_path):
    for f in (tmp_path / "yolo_dataset" / "images" / "val").iterdir():
        f.unlink()
    with pytest.raises(FileNotFoundError, match="create_split"):
        resolve_dataset_yaml(tiny_dataset, tmp_path / "data.yaml")


def test_resolve_dataset_yaml_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_dataset_yaml(tmp_path / "missing.yaml", tmp_path / "data.yaml")


def test_normalize_mixed_label_files(tmp_path):
    from src.vndcash.training.yolo_trainer import normalize_mixed_label_files

    labels = tmp_path / "labels" / "train"
    labels.mkdir(parents=True)
    mixed = labels / "mixed.txt"
    mixed.write_text("3 0.5 0.5 0.2 0.2\n5 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6\n", encoding="utf-8")
    pure_poly = labels / "poly.txt"
    pure_poly.write_text("5 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")

    assert normalize_mixed_label_files(tmp_path / "labels") == 1
    lines = mixed.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "3 0.5 0.5 0.2 0.2"
    assert [round(float(v), 6) for v in lines[1].split()] == [5, 0.2, 0.4, 0.2, 0.4]
    assert pure_poly.read_text(encoding="utf-8") == "5 0.1 0.2 0.3 0.2 0.3 0.6\n"  # giữ nguyên


def test_normalize_rejects_invalid_polygon_without_touching_files(tmp_path):
    from src.vndcash.training.yolo_trainer import normalize_mixed_label_files

    labels = tmp_path / "labels"
    labels.mkdir()
    good = labels / "a_good.txt"
    good_text = "3 0.5 0.5 0.2 0.2\n5 0.1 0.2 0.3 0.2 0.3 0.6\n"
    good.write_text(good_text, encoding="utf-8")
    (labels / "b_bad.txt").write_text("3 0.5 0.5 0.2 0.2\n0 0.1 0.2 0.3 0.4 0.5 0.6 0.7\n",
                                      encoding="utf-8")
    with pytest.raises(ValueError, match="b_bad.txt"):
        normalize_mixed_label_files(labels)
    assert good.read_text(encoding="utf-8") == good_text  # không sửa dở dang


def test_build_train_args_config_can_change_defaults(tmp_path):
    config = _make_config("x.yaml", tmp_path, deterministic=False, name="khac")
    config["training"]["project"] = None
    args = build_train_args(config, tmp_path / "d.yaml")
    assert args["deterministic"] is False
    assert args["name"] == "test_run"  # tên run luôn lấy từ model.run_name
    assert args["project"].replace("\\", "/").endswith("artifacts/runs")


# ----------------------------------------------------------------- CLI
def test_train_cli_collects_only_given_overrides():
    train_cli = _load_script("train")
    args = train_cli.parse_args(["--config", "a.yaml", "b.yaml", "--epochs", "2", "--device", "cpu"])
    assert args.config == ["a.yaml", "b.yaml"]
    assert train_cli.collect_overrides(args) == {"epochs": 2, "device": "cpu"}


def test_export_cli_missing_weights_exits(tmp_path):
    export_cli = _load_script("export_model")
    with pytest.raises(SystemExit):
        export_cli.main(["--weights", str(tmp_path / "none.pt")])


# ----------------------------------------------------------------- tích hợp
@pytest.mark.integration
def test_train_then_export_onnx_end_to_end(tiny_dataset, tmp_path):
    config = _make_config(tiny_dataset, tmp_path / "runs", batch=2, workers=0,
                          plots=False, seed=42)
    best_pt = train_yolo_model(config, overrides={"device": "cpu"})

    assert best_pt == (tmp_path / "runs" / "test_run" / "weights" / "best.pt").resolve()
    assert best_pt.is_file()
    summary = json.loads((best_pt.parent.parent / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["run_name"] == "test_run"

    export_cli = _load_script("export_model")
    onnx_path = tmp_path / "exported" / "best.onnx"
    assert export_cli.main(["--weights", str(best_pt), "--output", str(onnx_path),
                            "--imgsz", "64"]) == onnx_path
    assert onnx_path.stat().st_size > 0
