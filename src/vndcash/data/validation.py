"""YOLOv11 Bounding Box and Dataset Validation Module for VNDCash v2.

Stack: Stack 01 (Stack105)
Author: Nguyễn Đức Thịnh (22696331)

Responsibilities:
- Validate YOLO format bounding box coordinates [0.0, 1.0].
- Check class_id boundaries within [0, 8].
- Detect degenerate boxes (zero width/height, out of bounds).
- Enforce strict 1-to-1 matching between images and label files.
"""

from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from PIL import Image

from src.vndcash import CLASS_NAMES


def validate_yolo_label_file(
    label_path: Path,
    num_classes: int = len(CLASS_NAMES),
    fix_minor_overflow: bool = False,
) -> Tuple[bool, List[str], List[Dict[str, Any]]]:
    """Validates a single YOLO format .txt label file.

    Format: <class_id> <x_center> <y_center> <width> <height> (all normalized in [0, 1])

    Returns:
        (is_valid, list_of_errors, list_of_valid_boxes)
    """
    label_path = Path(label_path)
    if not label_path.exists():
        return False, [f"Label file not found: {label_path}"], []

    errors: List[str] = []
    boxes: List[Dict[str, Any]] = []

    try:
        content = label_path.read_text(encoding="utf-8").strip()
    except Exception as e:
        return False, [f"Failed to read file {label_path}: {e}"], []

    if not content:
        return True, [], []

    lines = content.splitlines()
    for line_idx, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            errors.append(f"Line {line_idx}: Expected at least 5 tokens, got {len(parts)}: '{line}'")
            continue

        try:
            class_id = int(parts[0])
            xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError as e:
            errors.append(f"Line {line_idx}: Value parsing error: {e}")
            continue

        if class_id < 0 or class_id >= num_classes:
            errors.append(f"Line {line_idx}: class_id {class_id} outside valid range [0, {num_classes - 1}]")

        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
            errors.append(f"Line {line_idx}: Center coords out of bounds: xc={xc}, yc={yc}")

        if w <= 0.0 or h <= 0.0:
            errors.append(f"Line {line_idx}: Non-positive dimension: width={w}, height={h}")

        if w > 1.0 or h > 1.0:
            errors.append(f"Line {line_idx}: Dimension exceeds 1.0: width={w}, height={h}")

        xmin = xc - w / 2.0
        ymin = yc - h / 2.0
        xmax = xc + w / 2.0
        ymax = yc + h / 2.0

        boxes.append({
            "class_id": class_id,
            "x_center": xc,
            "y_center": yc,
            "width": w,
            "height": h,
            "x_min": max(0.0, xmin),
            "y_min": max(0.0, ymin),
            "x_max": min(1.0, xmax),
            "y_max": min(1.0, ymax)
        })

    is_valid = len(errors) == 0
    return is_valid, errors, boxes


def validate_image_file(image_path: Path) -> Tuple[bool, Optional[str], Tuple[int, int]]:
    """Checks whether an image is readable and returns its dimensions."""
    image_path = Path(image_path)
    if not image_path.exists():
        return False, "File does not exist", (0, 0)
    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            size = img.size
        return True, None, size
    except Exception as e:
        return False, str(e), (0, 0)


def validate_yolo_dataset(
    images_dir: Path,
    labels_dir: Path,
    num_classes: int = len(CLASS_NAMES),
) -> Dict[str, Any]:
    """Validates an entire pair of images and labels directories."""
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)

    image_files = sorted([f for f in images_dir.iterdir() if f.suffix.lower() in [".jpg", ".jpeg", ".png"]])
    label_files = sorted([f for f in labels_dir.glob("*.txt")])

    img_stems = {f.stem for f in image_files}
    lbl_stems = {f.stem for f in label_files}

    missing_labels = [f.name for f in image_files if f.stem not in lbl_stems]
    missing_images = [f.name for f in label_files if f.stem not in img_stems]

    invalid_labels: Dict[str, List[str]] = {}
    total_boxes = 0

    for lbl in label_files:
        is_val, errs, boxes = validate_yolo_label_file(lbl, num_classes=num_classes)
        if not is_val:
            invalid_labels[lbl.name] = errs
        total_boxes += len(boxes)

    return {
        "total_images": len(image_files),
        "total_labels": len(label_files),
        "total_boxes": total_boxes,
        "missing_labels_count": len(missing_labels),
        "missing_images_count": len(missing_images),
        "invalid_labels_count": len(invalid_labels),
        "is_dataset_valid": (
            len(missing_labels) == 0 and len(missing_images) == 0 and len(invalid_labels) == 0
        ),
        "missing_labels": missing_labels[:20],
        "missing_images": missing_images[:20],
        "invalid_labels": invalid_labels,
    }
