"""[STACK 03 - Lê Quang Minh Nhật] Đánh giá mô hình trên tập Frozen Test.

Input:
    - weights_path (Path): Đường dẫn best.pt.
    - data_yaml (Path): Đường dẫn configs/vndcash_dataset.yaml.
Output:
    - evaluate_detector(...) -> dict: Trả về mAP@50, mAP@50-95, Precision, Recall,
      Latency (ms/ảnh) và FPS trên CPU.

Hai phép đo tách biệt (xem docs/experiment_protocol.md):
    1. Độ chính xác: ``model.val(split="test", conf=0.001)`` của Ultralytics trên tập test
       (296 ảnh, không dùng khi train/chọn checkpoint). conf thấp là chuẩn để tính mAP.
    2. Tốc độ end-to-end: ``model.predict`` từng ảnh một (batch 1) trên ảnh đã nạp sẵn vào
       bộ nhớ, gồm tiền xử lý + suy luận + NMS (giống một khung hình camera), có warm-up.
       Không dùng ``metrics.speed`` của ``val`` vì đó là batch 16 và chưa gồm toàn bộ pipeline.

Lưu ý dataset YAML (theo bàn giao Stack 02): không truyền thẳng configs/vndcash_dataset.yaml
cho Ultralytics vì ``path`` tương đối sẽ bị hiểu theo thư mục datasets toàn cục; luôn đi qua
``resolve_dataset_yaml`` để có bản YAML tuyệt đối.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from src.vndcash import CLASS_NAMES
from src.vndcash.utils.logger import get_logger
from src.vndcash.utils.paths import PROJECT_ROOT

if TYPE_CHECKING:  # pragma: no cover
    from ultralytics import YOLO

logger = get_logger(__name__)

DEFAULT_DATA_YAML = "data/processed/vnd_merged/data.yaml"  # test chưa từng train (scripts/build_merged_dataset.py)
DEFAULT_OUTPUT_DIR = "artifacts/reports/evaluation"
DEFAULT_SPLIT = "test"
VAL_CONF = 0.001  # ngưỡng chuẩn khi tính mAP (đường cong PR đầy đủ)
VAL_IOU = 0.7  # NMS IoU mặc định của Ultralytics khi val
DEFAULT_LATENCY_IMAGES = 50
DEFAULT_WARMUP = 5
SUMMARY_KEYS = ("map50", "map50_95", "precision", "recall", "latency_ms_mean", "fps")


def run_name_from_weights(weights_path: Union[str, Path]) -> str:
    """artifacts/runs/yolo11n_vndcash/weights/best.pt -> 'yolo11n_vndcash' (tên thư mục run)."""
    path = Path(weights_path)
    if path.parent.name == "weights" and path.parent.parent.name:
        return path.parent.parent.name
    return path.stem


def summarize_latency(times_ms: Sequence[float]) -> Dict[str, float]:
    """Thống kê độ trễ từng ảnh (ms) -> mean/median/p95/min/max và FPS = 1000 / mean."""
    values = np.asarray(list(times_ms), dtype=float)
    if not len(values):
        raise ValueError("Cần ít nhất một lần đo độ trễ.")
    mean = float(values.mean())
    return {
        "latency_ms_mean": round(mean, 2),
        "latency_ms_median": round(float(np.median(values)), 2),
        "latency_ms_p95": round(float(np.percentile(values, 95)), 2),
        "latency_ms_min": round(float(values.min()), 2),
        "latency_ms_max": round(float(values.max()), 2),
        "fps": round(1000.0 / mean, 2) if mean > 0 else float("inf"),
        "latency_runs": int(len(values)),
    }


def extract_det_metrics(metrics: Any, class_names: Sequence[str] = CLASS_NAMES) -> Dict[str, Any]:
    """Rút chỉ số từ ``DetMetrics`` của Ultralytics thành dict thuần Python.

    Returns:
        ``{map50, map50_95, precision, recall, per_class: {tên: {precision, recall, map50, map50_95}}}``.
        Lớp không có mẫu trong tập đánh giá không xuất hiện trong ``per_class``.
    """
    box = metrics.box
    per_class: Dict[str, Dict[str, float]] = {}
    for i, class_index in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        per_class[class_names[int(class_index)]] = {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "map50": round(float(ap50), 4),
            "map50_95": round(float(ap), 4),
        }
    return {
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "per_class": per_class,
    }


def measure_latency(
    model: "YOLO",
    images: Sequence[Union[str, Path, np.ndarray]],
    imgsz: int = 640,
    device: Optional[str] = "cpu",
    conf: float = 0.80,
    iou: float = 0.45,
    warmup: int = DEFAULT_WARMUP,
) -> Dict[str, float]:
    """Đo độ trễ end-to-end batch 1 (tiền xử lý + suy luận + NMS) trên ảnh đã nạp vào RAM."""
    import cv2

    frames: List[np.ndarray] = []
    for item in images:
        frame = item if isinstance(item, np.ndarray) else cv2.imread(str(item))
        if frame is not None:
            frames.append(frame)
    if not frames:
        raise ValueError("Không có ảnh hợp lệ để đo độ trễ.")

    kwargs = dict(imgsz=imgsz, device=device, conf=conf, iou=iou, verbose=False)
    for i in range(max(0, warmup)):
        model.predict(frames[i % len(frames)], **kwargs)

    times_ms = []
    for frame in frames:
        started = time.perf_counter()
        model.predict(frame, **kwargs)
        times_ms.append((time.perf_counter() - started) * 1000.0)
    return summarize_latency(times_ms)


def _split_images(resolved_yaml: Path, split: str) -> List[Path]:
    import yaml

    from src.vndcash.evaluation.error_analysis import IMAGE_EXTENSIONS

    with open(resolved_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not cfg.get(split):
        raise ValueError(f"Dataset YAML không khai báo tập '{split}'.")
    split_dir = Path(cfg["path"]) / cfg[split]
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Không có thư mục ảnh tập '{split}': {split_dir}")
    return sorted(p for p in split_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def evaluate_detector(
    weights_path: Union[str, Path],
    data_yaml: Union[str, Path] = DEFAULT_DATA_YAML,
    split: str = DEFAULT_SPLIT,
    imgsz: int = 640,
    batch: int = 16,
    device: Optional[str] = "cpu",
    latency_images: int = DEFAULT_LATENCY_IMAGES,
    warmup: int = DEFAULT_WARMUP,
    latency_conf: float = 0.80,
    latency_iou: float = 0.45,
    output_dir: Union[str, Path] = DEFAULT_OUTPUT_DIR,
    plots: bool = True,
) -> Dict[str, Any]:
    """Đánh giá một checkpoint trên tập Frozen Test và ghi ``<output_dir>/<run>/metrics.json``.

    Args:
        weights_path: best.pt đã huấn luyện (9 lớp đúng thứ tự CLASS_NAMES).
        data_yaml: dataset YAML của dự án (sẽ được chuẩn hóa đường dẫn).
        split: Tập đánh giá; chính thức là ``test``, ``val`` dùng để tinh chỉnh tham số.
        device: Mặc định ``cpu`` vì FPS mục tiêu là trên CPU/Webcam.
        latency_images: Số ảnh đầu của tập dùng để đo độ trễ (0 = bỏ qua đo tốc độ).
        latency_conf / latency_iou: Ngưỡng khi đo tốc độ, khớp configs/inference.yaml.
        plots: Cho Ultralytics lưu PR curve / confusion matrix vào thư mục ``ultralytics_val``.

    Returns:
        dict gồm map50, map50_95, precision, recall, per_class, các chỉ số latency/fps và
        thông tin cấu hình đánh giá.
    """
    from src.vndcash.models.detector_factory import load_vndcash_detector
    from src.vndcash.training.yolo_trainer import resolve_dataset_yaml, resolve_project_path

    weights = resolve_project_path(weights_path)
    run_name = run_name_from_weights(weights)
    run_dir = resolve_project_path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    resolved_yaml = resolve_dataset_yaml(data_yaml, run_dir / "dataset_resolved.yaml")
    model = load_vndcash_detector(weights)

    logger.info("Đánh giá '%s' trên tập %s (device=%s, imgsz=%d)", run_name, split, device, imgsz)
    started = time.perf_counter()
    val_metrics = model.val(
        data=str(resolved_yaml), split=split, imgsz=imgsz, batch=batch, device=device,
        conf=VAL_CONF, iou=VAL_IOU, plots=plots, verbose=False,
        project=str(run_dir), name="ultralytics_val", exist_ok=True,
    )
    result: Dict[str, Any] = {
        "run_name": run_name,
        "weights": _relative(weights),
        "split": split,
        "device": str(device),
        "imgsz": imgsz,
        **extract_det_metrics(val_metrics),
        "val_speed_ms": {k: round(float(v), 2) for k, v in (getattr(val_metrics, "speed", {}) or {}).items()},
        "val_seconds": round(time.perf_counter() - started, 1),
    }

    if latency_images > 0:
        images = _split_images(resolved_yaml, split)[:latency_images]
        result.update(measure_latency(model, images, imgsz=imgsz, device=device,
                                      conf=latency_conf, iou=latency_iou, warmup=warmup))
        result["latency_protocol"] = (
            f"batch 1, {len(images)} ảnh tập {split}, warm-up {warmup}, "
            f"conf={latency_conf}, iou={latency_iou}, đã gồm tiền xử lý + NMS"
        )

    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info("%s: mAP@50=%.4f mAP@50-95=%.4f P=%.4f R=%.4f%s", run_name, result["map50"],
                result["map50_95"], result["precision"], result["recall"],
                f" | {result['latency_ms_mean']} ms ≈ {result['fps']} FPS" if "fps" in result else "")
    return result


def compare_models(results: Sequence[Mapping[str, Any]], keys: Sequence[str] = SUMMARY_KEYS) -> "Any":
    """Bảng so sánh các mô hình (pandas.DataFrame, mỗi hàng một run)."""
    import pandas as pd

    rows = [{"run_name": r["run_name"], **{k: r.get(k) for k in keys}} for r in results]
    return pd.DataFrame(rows).set_index("run_name")


def _relative(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()
