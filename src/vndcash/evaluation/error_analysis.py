"""[STACK 03 - Lê Quang Minh Nhật] Phân tích lỗi dự đoán (False Positives & Missed Boxes).

Input:
    - weights_path (Path), test_images_dir (Path), output_dir (Path).
Output:
    - export_error_cases(...) -> dict: Lưu các ảnh dự đoán sai mệnh giá hoặc bỏ sót tờ tiền
      vào ``output_dir/images/`` (cột ``error_image`` của per_image.csv là đường dẫn tương đối
      ``output_dir``), kèm ``error_cases.csv``, ``per_image.csv``,
      ``confusion_matrix.csv/.png`` và ``error_summary.json``; trả về dict tóm tắt.

Quy ước so khớp (ở ngưỡng vận hành ``conf`` = 0.80 như ứng dụng thật):
    - Mỗi dự đoán (xét theo confidence giảm dần) ghép với hộp nhãn chưa ghép có IoU lớn nhất.
    - IoU >= ``iou_threshold`` và đúng mệnh giá  -> ``tp``.
    - IoU >= ``iou_threshold`` nhưng sai mệnh giá -> ``wrong_class`` (nhầm mệnh giá: cộng sai tiền).
    - Dự đoán không ghép được                     -> ``false_positive`` (báo thừa tờ tiền).
    - Hộp nhãn không được ghép                    -> ``missed`` (bỏ sót tờ tiền).
Ma trận nhầm lẫn có thêm lớp ``background`` (chỉ số 9): hàng = nhãn thật, cột = dự đoán.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from src.vndcash import CLASS_NAMES
from src.vndcash.utils.logger import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from ultralytics import YOLO

logger = get_logger(__name__)

ERROR_TYPES = ("wrong_class", "false_positive", "missed")
MATCH_TYPES = ("tp",) + ERROR_TYPES
BACKGROUND = "background"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_CONF = 0.80
DEFAULT_IOU_MATCH = 0.5
DEFAULT_NMS_IOU = 0.45

# Màu BGR để vẽ ảnh lỗi: nhãn thật xanh lá, dự đoán đúng xanh dương, dự đoán lỗi đỏ
_GT_COLOR = (0, 160, 0)
_TP_COLOR = (224, 125, 37)
_ERR_COLOR = (0, 0, 220)


# ----------------------------------------------------------------- đọc nhãn YOLO
def parse_yolo_label_line(line: str) -> Tuple[int, Tuple[float, float, float, float]]:
    """Đọc một dòng nhãn YOLO (bbox 5 cột hoặc polygon) -> (class_id, (x1, y1, x2, y2) chuẩn hóa).

    Polygon (định dạng segmentation Roboflow) được quy về hộp bao ngoài, giống cách
    Ultralytics xử lý khi train task detect.

    Raises:
        ValueError: Dòng không đúng định dạng.
    """
    parts = line.split()
    if len(parts) < 5:
        raise ValueError(f"Dòng nhãn thiếu cột: '{line}'")
    class_id = int(float(parts[0]))
    coords = [float(v) for v in parts[1:]]
    if len(coords) == 4:
        cx, cy, w, h = coords
        box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs, ys = coords[0::2], coords[1::2]
        box = (min(xs), min(ys), max(xs), max(ys))
    else:
        raise ValueError(f"Dòng nhãn không phải bbox hay polygon hợp lệ: '{line}'")
    x1, y1, x2, y2 = (min(1.0, max(0.0, v)) for v in box)
    return class_id, (x1, y1, x2, y2)


def load_yolo_labels(label_path: Union[str, Path], width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """Đọc tệp nhãn YOLO -> (boxes [N, 4] xyxy theo pixel, class_ids [N]). Tệp không có -> rỗng."""
    label_path = Path(label_path)
    boxes: List[Tuple[float, float, float, float]] = []
    classes: List[int] = []
    if label_path.is_file():
        for raw in label_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            try:
                class_id, (x1, y1, x2, y2) = parse_yolo_label_line(raw.strip())
            except ValueError as exc:
                raise ValueError(f"{label_path}: {exc}") from exc
            boxes.append((x1 * width, y1 * height, x2 * width, y2 * height))
            classes.append(class_id)
    return np.asarray(boxes, dtype=float).reshape(-1, 4), np.asarray(classes, dtype=int)


# ----------------------------------------------------------------- so khớp
def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """IoU từng cặp giữa hai tập hộp xyxy -> ma trận [len(a), len(b)]."""
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = np.clip(a[:, 2:] - a[:, :2], 0, None).prod(axis=1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0, None).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match_detections(
    gt_boxes: np.ndarray,
    gt_classes: Sequence[int],
    pred_boxes: np.ndarray,
    pred_classes: Sequence[int],
    pred_confs: Sequence[float],
    iou_threshold: float = DEFAULT_IOU_MATCH,
) -> List[Dict[str, Any]]:
    """Ghép dự đoán với nhãn thật của một ảnh (tham lam theo confidence giảm dần).

    Returns:
        Danh sách bản ghi ``{type, gt_class, pred_class, confidence, iou, gt_index, pred_index}``;
        ``gt_class`` / ``pred_class`` là None với ``false_positive`` / ``missed``.
    """
    gt_classes = [int(c) for c in gt_classes]
    pred_classes = [int(c) for c in pred_classes]
    pred_confs = [float(c) for c in pred_confs]
    ious = box_iou(pred_boxes, gt_boxes)
    unmatched_gt = set(range(len(gt_classes)))
    records: List[Dict[str, Any]] = []

    for p in sorted(range(len(pred_classes)), key=lambda i: -pred_confs[i]):
        best_gt, best_iou = None, 0.0
        for g in unmatched_gt:
            if ious[p, g] > best_iou:
                best_gt, best_iou = g, float(ious[p, g])
        if best_gt is not None and best_iou >= iou_threshold:
            unmatched_gt.discard(best_gt)
            same = gt_classes[best_gt] == pred_classes[p]
            records.append({
                "type": "tp" if same else "wrong_class",
                "gt_class": gt_classes[best_gt], "pred_class": pred_classes[p],
                "confidence": pred_confs[p], "iou": best_iou,
                "gt_index": best_gt, "pred_index": p,
            })
        else:
            records.append({
                "type": "false_positive", "gt_class": None, "pred_class": pred_classes[p],
                "confidence": pred_confs[p], "iou": best_iou,
                "gt_index": None, "pred_index": p,
            })

    for g in sorted(unmatched_gt):
        records.append({
            "type": "missed", "gt_class": gt_classes[g], "pred_class": None,
            "confidence": None, "iou": None, "gt_index": g, "pred_index": None,
        })
    return records


def build_confusion_matrix(records: Iterable[Mapping], num_classes: int = len(CLASS_NAMES)) -> np.ndarray:
    """Ma trận nhầm lẫn [nc+1, nc+1] (hàng = thật, cột = dự đoán, chỉ số nc = background)."""
    matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=int)
    for rec in records:
        gt = num_classes if rec["gt_class"] is None else int(rec["gt_class"])
        pred = num_classes if rec["pred_class"] is None else int(rec["pred_class"])
        matrix[gt, pred] += 1
    return matrix


def summarize_records(records: Sequence[Mapping], class_names: Sequence[str] = CLASS_NAMES) -> Dict[str, Any]:
    """Đếm số lượng theo loại kết quả, tổng và theo từng mệnh giá (theo nhãn thật, FP theo dự đoán)."""
    totals = {t: 0 for t in MATCH_TYPES}
    per_class = {name: {t: 0 for t in MATCH_TYPES} for name in class_names}
    for rec in records:
        totals[rec["type"]] += 1
        class_id = rec["pred_class"] if rec["type"] == "false_positive" else rec["gt_class"]
        per_class[class_names[int(class_id)]][rec["type"]] += 1
    for counts in per_class.values():
        num_gt = counts["tp"] + counts["wrong_class"] + counts["missed"]
        counts["num_gt"] = num_gt
        counts["error_rate"] = round((num_gt - counts["tp"]) / num_gt, 4) if num_gt else 0.0
    num_gt = totals["tp"] + totals["wrong_class"] + totals["missed"]
    num_pred = totals["tp"] + totals["wrong_class"] + totals["false_positive"]
    return {
        "totals": totals,
        "num_gt": num_gt,
        "num_pred": num_pred,
        "precision": round(totals["tp"] / num_pred, 4) if num_pred else 0.0,
        "recall": round(totals["tp"] / num_gt, 4) if num_gt else 0.0,
        "per_class": per_class,
    }


# ----------------------------------------------------------------- xuất kết quả
def plot_confusion_matrix(
    matrix: np.ndarray,
    output_path: Union[str, Path],
    class_names: Sequence[str] = CLASS_NAMES,
    normalize: bool = True,
    title: str = "Ma trận nhầm lẫn (hàng: nhãn thật, cột: dự đoán)",
) -> Path:
    """Vẽ ma trận nhầm lẫn (một màu xanh nhạt -> đậm, mỗi ô ghi số) ra tệp PNG.

    Khi ``normalize``: các hàng mệnh giá chuẩn hóa theo hàng (ô ghi tỷ lệ + số hộp); hàng
    ``background`` (báo thừa) không có "tổng nhãn thật" để chia nên chỉ ghi số hộp, không tô màu.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    labels = list(class_names) + [BACKGROUND]
    data = matrix.astype(float)
    if normalize:
        row_sums = data.sum(axis=1, keepdims=True)
        data = np.divide(data, row_sums, out=np.zeros_like(data), where=row_sums > 0)
        data[-1, :] = 0.0
    cmap = LinearSegmentedColormap.from_list("vndcash_blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])

    fig, ax = plt.subplots(figsize=(9, 7.5))
    image = ax.imshow(data, cmap=cmap, vmin=0, vmax=1 if normalize else max(1, data.max()))
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(title)
    threshold = (1 if normalize else data.max()) * 0.55
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if matrix[i, j] == 0:
                continue
            if not normalize:
                text = str(int(matrix[i, j]))
            elif i == len(labels) - 1:
                text = f"{int(matrix[i, j])} FP"
            else:
                text = f"{data[i, j]:.2f}\n({int(matrix[i, j])})"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="#ffffff" if data[i, j] > threshold else "#1f1f1f")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04,
                 label="Tỷ lệ theo hàng" if normalize else "Số hộp")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def draw_error_image(
    image: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: Sequence[int],
    pred_boxes: np.ndarray,
    pred_classes: Sequence[int],
    pred_confs: Sequence[float],
    records: Sequence[Mapping],
    class_names: Sequence[str] = CLASS_NAMES,
) -> np.ndarray:
    """Vẽ nhãn thật (xanh lá, nét mảnh) và dự đoán (xanh dương = đúng, đỏ = lỗi) lên bản sao ảnh."""
    import cv2

    canvas = image.copy()
    thickness = max(2, round(max(canvas.shape[:2]) / 400))
    font_scale = max(0.5, max(canvas.shape[:2]) / 1400)
    pred_type = {rec["pred_index"]: rec["type"] for rec in records if rec["pred_index"] is not None}
    missed = {rec["gt_index"] for rec in records if rec["type"] == "missed"}

    for g, (box, cls) in enumerate(zip(gt_boxes, gt_classes)):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        color = _ERR_COLOR if g in missed else _GT_COLOR
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(1, thickness // 2))
        label = f"GT {class_names[int(cls)]}" + (" (MISSED)" if g in missed else "")
        cv2.putText(canvas, label, (x1 + 4, y2 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, max(1, thickness // 2), cv2.LINE_AA)

    for p, (box, cls, conf) in enumerate(zip(pred_boxes, pred_classes, pred_confs)):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        kind = pred_type.get(p, "tp")
        color = _TP_COLOR if kind == "tp" else _ERR_COLOR
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = f"{class_names[int(cls)]} {conf:.2f}" + ("" if kind == "tp" else f" [{kind}]")
        cv2.putText(canvas, label, (x1 + 4, max(y1 - 8, 16)), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, thickness, cv2.LINE_AA)
    return canvas


def _list_images(images_dir: Path) -> List[Path]:
    return sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def _default_labels_dir(images_dir: Path) -> Path:
    """.../images/test -> .../labels/test (cấu trúc Ultralytics)."""
    parts = list(Path(images_dir).parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    raise ValueError(f"Không suy ra được thư mục nhãn từ {images_dir}; hãy truyền labels_dir.")


def export_error_cases(
    weights_path: Union[str, Path, "YOLO"],
    test_images_dir: Union[str, Path],
    output_dir: Union[str, Path],
    labels_dir: Optional[Union[str, Path]] = None,
    conf: float = DEFAULT_CONF,
    iou_threshold: float = DEFAULT_IOU_MATCH,
    nms_iou: float = DEFAULT_NMS_IOU,
    imgsz: int = 640,
    device: Optional[str] = "cpu",
    save_images: bool = True,
    max_images: Optional[int] = None,
) -> Dict[str, Any]:
    """Chạy dự đoán trên tập test, ghép với nhãn thật và lưu các ca lỗi.

    Args:
        weights_path: Đường dẫn best.pt (hoặc đối tượng YOLO đã nạp).
        test_images_dir: Thư mục ảnh, vd. data/processed/yolo_dataset/images/test.
        output_dir: Nơi lưu kết quả (vd. artifacts/reports/evaluation/yolo11n_vndcash/errors).
        labels_dir: Thư mục nhãn; mặc định suy ra bằng cách đổi ``images`` -> ``labels``.
        conf: Ngưỡng confidence vận hành (mặc định 0.80 như configs/inference.yaml).
        iou_threshold: IoU tối thiểu để coi dự đoán khớp một hộp nhãn.
        nms_iou: Ngưỡng IoU của NMS khi dự đoán.
        save_images: Lưu ảnh có lỗi đã vẽ hộp vào ``output_dir/images``.
        max_images: Chỉ xét N ảnh đầu (smoke test).

    Returns:
        dict tóm tắt (như ``error_summary.json``).
    """
    import cv2
    import pandas as pd

    from src.vndcash.models.detector_factory import load_vndcash_detector

    images_dir = Path(test_images_dir)
    labels_dir = Path(labels_dir) if labels_dir is not None else _default_labels_dir(images_dir)
    output_dir = Path(output_dir)
    image_out = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_images:
        image_out.mkdir(parents=True, exist_ok=True)

    images = _list_images(images_dir)
    if max_images is not None:
        images = images[:max_images]
    if not images:
        raise FileNotFoundError(f"Không có ảnh nào trong {images_dir}.")

    model = weights_path if hasattr(weights_path, "predict") else load_vndcash_detector(weights_path)

    all_records: List[Dict[str, Any]] = []
    per_image: List[Dict[str, Any]] = []
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            logger.warning("Bỏ qua ảnh không đọc được: %s", image_path)
            continue
        height, width = image.shape[:2]
        gt_boxes, gt_classes = load_yolo_labels(labels_dir / f"{image_path.stem}.txt", width, height)

        result = model.predict(image, conf=conf, iou=nms_iou, imgsz=imgsz, device=device, verbose=False)[0]
        pred_boxes = result.boxes.xyxy.cpu().numpy()
        pred_classes = result.boxes.cls.cpu().numpy().astype(int)
        pred_confs = result.boxes.conf.cpu().numpy()

        records = match_detections(gt_boxes, gt_classes, pred_boxes, pred_classes, pred_confs, iou_threshold)
        counts = {t: sum(r["type"] == t for r in records) for t in MATCH_TYPES}
        has_error = any(counts[t] for t in ERROR_TYPES)
        error_image = ""
        if has_error and save_images:
            canvas = draw_error_image(image, gt_boxes, gt_classes, pred_boxes, pred_classes, pred_confs, records)
            cv2.imwrite(str(image_out / f"{image_path.stem}.jpg"), canvas)
            error_image = f"images/{image_path.stem}.jpg"  # tương đối output_dir

        for rec in records:
            all_records.append({
                "filename": image_path.name,
                **{k: rec[k] for k in ("type", "confidence", "iou")},
                "gt_class": None if rec["gt_class"] is None else CLASS_NAMES[rec["gt_class"]],
                "pred_class": None if rec["pred_class"] is None else CLASS_NAMES[rec["pred_class"]],
                "gt_class_id": rec["gt_class"],
                "pred_class_id": rec["pred_class"],
            })
        gt_total = sum(int(CLASS_NAMES[c]) for c in gt_classes)
        pred_total = sum(int(CLASS_NAMES[c]) for c in pred_classes)
        per_image.append({
            "filename": image_path.name,
            "num_gt": len(gt_classes),
            "num_pred": len(pred_classes),
            **counts,
            "has_error": has_error,
            "gt_total_vnd": gt_total,
            "pred_total_vnd": pred_total,
            "total_correct": gt_total == pred_total,
            "error_image": error_image,
        })

    record_columns = ["filename", "type", "confidence", "iou", "gt_class", "pred_class",
                      "gt_class_id", "pred_class_id"]
    records_df = pd.DataFrame(all_records, columns=record_columns)
    per_image_df = pd.DataFrame(per_image)
    error_df = records_df[records_df["type"] != "tp"]
    error_df.to_csv(output_dir / "error_cases.csv", index=False)
    per_image_df.to_csv(output_dir / "per_image.csv", index=False)

    id_records = [{"type": r["type"], "gt_class": r["gt_class_id"], "pred_class": r["pred_class_id"]}
                  for r in all_records]
    matrix = build_confusion_matrix(id_records)
    labels = list(CLASS_NAMES) + [BACKGROUND]
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(output_dir / "confusion_matrix.csv")
    plot_confusion_matrix(matrix, output_dir / "confusion_matrix.png")

    summary = summarize_records(id_records)
    summary.update({
        "conf_threshold": conf,
        "iou_match_threshold": iou_threshold,
        "num_images": len(per_image_df),
        "images_with_error": int(per_image_df["has_error"].sum()) if len(per_image_df) else 0,
        "images_total_correct": int(per_image_df["total_correct"].sum()) if len(per_image_df) else 0,
    })
    summary["total_amount_accuracy"] = (
        round(summary["images_total_correct"] / summary["num_images"], 4) if summary["num_images"] else 0.0
    )
    with open(output_dir / "error_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(
        "Phân tích lỗi %d ảnh: %d ảnh có lỗi, tổng tiền đúng %.1f%% | %s",
        summary["num_images"], summary["images_with_error"],
        100 * summary["total_amount_accuracy"], summary["totals"],
    )
    return summary
