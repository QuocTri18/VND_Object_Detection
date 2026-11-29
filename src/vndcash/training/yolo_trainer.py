"""[STACK 02 - Tô Quang Dũng] Quản lý tiến trình huấn luyện YOLOv11.

Input:
    - config (dict): Cấu hình đọc từ configs/yolo11n.yaml hoặc configs/yolo11s.yaml.
Output:
    - train_yolo_model(config: dict) -> Path: Huấn luyện và trả về đường dẫn tệp best.pt.

Luồng xử lý:
    1. Kiểm tra cấu hình (khối ``model`` + ``training``).
    2. Chuẩn hóa dataset YAML: đường dẫn ``path`` tương đối được tính theo vị trí tệp YAML
       (Ultralytics mặc định tính theo thư mục datasets toàn cục nên dễ trỏ sai).
    3. Cố định seed, khởi tạo mô hình qua ``create_yolo_detector`` và gọi ``YOLO.train``.
    4. Kết quả: ``<project>/<run_name>/weights/best.pt`` + ``train_summary.json`` cùng thư mục.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import yaml

from src.vndcash.models.detector_factory import create_yolo_detector
from src.vndcash.utils.logger import get_logger
from src.vndcash.utils.paths import PROJECT_ROOT
from src.vndcash.utils.seed import set_seed

logger = get_logger(__name__)

REQUIRED_MODEL_KEYS = ("weights", "run_name")
REQUIRED_TRAINING_KEYS = ("data_yaml", "epochs", "imgsz")
DEFAULT_PROJECT = "artifacts/runs"
RESOLVED_DATA_FILENAME = "dataset_resolved.yaml"
SUMMARY_FILENAME = "train_summary.json"
SPLIT_KEYS = ("train", "val")
# Khóa trong khối training được đổi tên / xử lý riêng, không truyền thẳng cho Ultralytics
CUSTOM_TRAINING_KEYS = frozenset({"data_yaml", "project", "data", "name"})


def validate_config(config: Mapping[str, Any]) -> None:
    """Kiểm tra cấu hình huấn luyện có đủ khóa bắt buộc và giá trị hợp lệ.

    Raises:
        ValueError: Thiếu khối/khóa bắt buộc hoặc giá trị không hợp lệ.
    """
    if not isinstance(config, Mapping):
        raise ValueError("Cấu hình phải là dict đọc từ tệp YAML.")

    for section, keys in (("model", REQUIRED_MODEL_KEYS), ("training", REQUIRED_TRAINING_KEYS)):
        block = config.get(section)
        if not isinstance(block, Mapping):
            raise ValueError(f"Cấu hình thiếu khối '{section}:'.")
        missing = [key for key in keys if block.get(key) in (None, "")]
        if missing:
            raise ValueError(f"Khối '{section}' thiếu khóa: {missing}.")

    training = config["training"]
    for key in ("epochs", "imgsz"):
        value = training[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"training.{key} phải là số nguyên dương, nhận được: {value!r}.")


def resolve_project_path(path_value: str | Path, base_dir: Path = PROJECT_ROOT) -> Path:
    """Đổi đường dẫn tương đối (theo gốc dự án) thành đường dẫn tuyệt đối."""
    path = Path(path_value)
    return path if path.is_absolute() else (base_dir / path).resolve()


def polygon_line_to_bbox(line: str) -> str:
    """Đổi một dòng nhãn polygon YOLO thành dòng bbox ``cls cx cy w h`` (hộp bao ngoài).

    Raises:
        ValueError: Dòng không phải polygon hợp lệ (ít hơn 3 điểm, số tọa độ lẻ, không phải số).
    """
    parts = line.split()
    coords = [float(v) for v in parts[1:]]
    if len(coords) < 6 or len(coords) % 2:
        raise ValueError(f"Dòng polygon không hợp lệ ({len(coords)} tọa độ): '{line}'")
    xs, ys = coords[0::2], coords[1::2]
    x_min, x_max = max(0.0, min(xs)), min(1.0, max(xs))
    y_min, y_max = max(0.0, min(ys)), min(1.0, max(ys))
    return (f"{parts[0]} {(x_min + x_max) / 2:.6f} {(y_min + y_max) / 2:.6f} "
            f"{x_max - x_min:.6f} {y_max - y_min:.6f}")


def normalize_mixed_label_files(labels_dir: Path) -> int:
    """Chuẩn hóa tệp nhãn trộn bbox (5 cột) và polygon: đổi các dòng polygon về bbox.

    Ultralytics (>= 8.4) coi tệp trộn là lỗi ("labels mix segment and detection rows") và
    LOẠI BỎ cả ảnh khỏi train/val/test (bản 8.3 cũ hơn thì hiểu dòng bbox thành 2 điểm polygon
    -> hộp sai). Tệp thuần một dạng được giữ nguyên. Toàn bộ tệp được kiểm tra trước, chỉ ghi
    khi mọi dòng hợp lệ; mỗi tệp ghi qua tệp tạm rồi ``replace`` nên không bị ghi dở.

    Returns:
        Số tệp đã chuẩn hóa.

    Raises:
        ValueError: Có dòng polygon không hợp lệ (nêu rõ tệp), khi đó không tệp nào bị sửa.
    """
    pending = []
    for label_file in sorted(Path(labels_dir).rglob("*.txt")):
        lines = [ln.strip() for ln in label_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if {len(ln.split()) == 5 for ln in lines} != {True, False}:
            continue
        try:
            new_lines = [ln if len(ln.split()) == 5 else polygon_line_to_bbox(ln) for ln in lines]
        except ValueError as exc:
            raise ValueError(f"{label_file}: {exc}") from exc
        pending.append((label_file, new_lines))

    for label_file, new_lines in pending:
        tmp_file = label_file.with_suffix(".txt.tmp")
        tmp_file.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        tmp_file.replace(label_file)
    fixed = len(pending)
    if fixed:
        for cache in Path(labels_dir).rglob("*.cache"):
            cache.unlink()
        logger.info("Đã chuẩn hóa %d tệp nhãn trộn bbox/polygon trong %s", fixed, labels_dir)
    return fixed


def resolve_dataset_yaml(
    data_yaml: str | Path,
    output_path: Path,
    normalize_labels: bool = True,
) -> Path:
    """Tạo bản dataset YAML với ``path`` tuyệt đối và kiểm tra dữ liệu đã sẵn sàng.

    Args:
        data_yaml: Tệp cấu hình dataset (vd. configs/vndcash_dataset.yaml).
        output_path: Nơi ghi bản YAML đã chuẩn hóa.
        normalize_labels: Gọi ``normalize_mixed_label_files`` trên ``<dataset>/labels``
            (chỉ sửa tệp nhãn trộn bbox/polygon trong bản sao data/processed, để Ultralytics
            không loại bỏ các ảnh đó). Đặt False nếu chỉ cần YAML.

    Returns:
        Đường dẫn tệp YAML đã chuẩn hóa.

    Raises:
        FileNotFoundError: Không có tệp YAML hoặc thư mục ảnh train/val.
        ValueError: YAML thiếu ``names``.
    """
    source = resolve_project_path(data_yaml)
    if not source.is_file():
        raise FileNotFoundError(f"Không tìm thấy dataset YAML: {source}")

    with open(source, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f) or {}

    if not data_cfg.get("names"):
        raise ValueError(f"Dataset YAML {source} thiếu khóa 'names'.")

    root_value = data_cfg.get("path") or "."
    root = Path(root_value)
    root = root if root.is_absolute() else (source.parent / root).resolve()

    for split in SPLIT_KEYS:
        split_dir = root / str(data_cfg.get(split, ""))
        if not data_cfg.get(split) or not split_dir.is_dir() or not any(split_dir.iterdir()):
            raise FileNotFoundError(
                f"Tập '{split}' trống hoặc không tồn tại: {split_dir}. "
                "Hãy chạy Stack 01: python scripts/create_split.py"
            )

    if normalize_labels:
        normalize_mixed_label_files(root / "labels")

    resolved_cfg = {**data_cfg, "path": root.as_posix()}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_cfg, f, sort_keys=False, allow_unicode=True)
    return output_path


def build_train_args(
    config: Mapping[str, Any],
    data_yaml_path: Path,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Ánh xạ cấu hình YAML của dự án sang tham số ``YOLO.train``.

    Mọi khóa khác trong khối ``training`` (batch, patience, optimizer, lr0, seed, device,
    workers, ...) được truyền nguyên cho Ultralytics. ``overrides`` (từ CLI) ghi đè cuối cùng;
    giá trị None trong overrides bị bỏ qua.
    """
    training = config["training"]
    passthrough = {k: v for k, v in training.items() if k not in CUSTOM_TRAINING_KEYS}
    cli_overrides = {k: v for k, v in (overrides or {}).items() if v is not None}

    return {
        "exist_ok": True,  # giữ đúng đường dẫn <project>/<run_name>/weights/best.pt
        "deterministic": True,
        **passthrough,  # cấu hình YAML được phép đổi 2 mặc định trên
        "data": str(data_yaml_path),
        "project": str(resolve_project_path(training.get("project") or DEFAULT_PROJECT)),
        "name": config["model"]["run_name"],
        **cli_overrides,
    }


def _to_jsonable(value: Any) -> Any:
    """Đổi số kiểu numpy/torch sang kiểu Python để ghi JSON."""
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _relative_to_root(path: Path) -> str:
    """Đường dẫn dạng posix tương đối gốc dự án (giữ tuyệt đối nếu nằm ngoài dự án)."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).resolve().as_posix()


def write_train_summary(
    save_dir: Path,
    config: Mapping[str, Any],
    train_args: Mapping[str, Any],
    metrics: Mapping[str, Any],
    elapsed_seconds: float,
) -> Path:
    """Ghi train_summary.json (cấu hình, tham số thực tế, chỉ số val của best.pt, thời gian)."""
    summary = {
        "run_name": config["model"]["run_name"],
        "weights_init": str(config["model"]["weights"]),
        "best_pt": _relative_to_root(save_dir / "weights" / "best.pt"),
        "elapsed_minutes": round(elapsed_seconds / 60, 2),
        "val_metrics_best": _to_jsonable(metrics),
        "train_args": _to_jsonable(train_args),
        "config": _to_jsonable(config),
    }
    path = save_dir / SUMMARY_FILENAME
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return path


def train_yolo_model(
    config: Mapping[str, Any],
    overrides: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Huấn luyện YOLOv11 theo cấu hình và trả về đường dẫn best.pt.

    Args:
        config: dict đọc từ configs/yolo11n.yaml hoặc configs/yolo11s.yaml.
        overrides: Tham số ghi đè (vd. {"epochs": 1, "device": "cpu", "fraction": 0.1}).

    Returns:
        Đường dẫn tuyệt đối tới ``<project>/<run_name>/weights/best.pt``.

    Raises:
        ValueError / FileNotFoundError: Cấu hình hoặc dữ liệu không hợp lệ.
        RuntimeError: Huấn luyện xong nhưng không sinh ra best.pt.
    """
    validate_config(config)
    training = config["training"]
    run_name = config["model"]["run_name"]
    run_dir = resolve_project_path(training.get("project") or DEFAULT_PROJECT) / run_name

    data_yaml_path = resolve_dataset_yaml(training["data_yaml"], run_dir / RESOLVED_DATA_FILENAME)
    train_args = build_train_args(config, data_yaml_path, overrides)

    set_seed(int(train_args.get("seed", 42)))
    model = create_yolo_detector(config["model"]["weights"])

    logger.info("Bắt đầu huấn luyện '%s' từ '%s' (%s epoch, imgsz=%s)",
                run_name, config["model"]["weights"], train_args["epochs"], train_args["imgsz"])
    started = time.perf_counter()
    model.train(**train_args)
    elapsed = time.perf_counter() - started

    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        raise RuntimeError(f"Huấn luyện kết thúc nhưng không tìm thấy {best_pt}.")

    metrics = getattr(model.trainer, "metrics", None) or {}
    summary_path = write_train_summary(save_dir, config, train_args, metrics, elapsed)
    logger.info("Hoàn tất sau %.1f phút. best.pt: %s | summary: %s",
                elapsed / 60, best_pt, summary_path)
    return best_pt.resolve()
