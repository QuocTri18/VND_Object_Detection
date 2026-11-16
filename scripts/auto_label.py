"""[STACK 01 - CLI] Chạy gán nhãn bán tự động cho toàn bộ ảnh đơn trong data/raw/.

Cách chạy:
    python scripts/auto_label.py
    python scripts/auto_label.py --save-preview
"""

import argparse
import csv
import sys
from pathlib import Path
import cv2
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vndcash import CLASS_NAMES, DENOM_FOLDER_TO_ID, EXCLUDED_FOLDERS
from src.vndcash.data.auto_labeler import detect_single_banknote_bbox, format_yolo_line

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run_auto_labeling(save_preview: bool = False) -> None:
    raw_dir = PROJECT_ROOT / "data" / "raw"
    ann_dir = PROJECT_ROOT / "data" / "annotations"
    preview_dir = PROJECT_ROOT / "artifacts" / "figures" / "auto_label_preview"

    ann_dir.mkdir(parents=True, exist_ok=True)
    if save_preview:
        preview_dir.mkdir(parents=True, exist_ok=True)

    review_records = []
    total_processed = 0
    confident_count = 0

    for folder in sorted(raw_dir.iterdir()):
        if not folder.is_dir():
            continue
        if folder.name in EXCLUDED_FOLDERS:
            print(f"[BỎ QUA] Thư mục ngoại lai/đa vật thể: {folder.name}")
            continue
        if folder.name not in DENOM_FOLDER_TO_ID:
            print(f"[CẢNH BÁO] Thư mục lạ không nằm trong 9 mệnh giá: {folder.name}")
            continue

        class_id = DENOM_FOLDER_TO_ID[folder.name]
        denom_name = CLASS_NAMES[class_id]
        target_ann_subdir = ann_dir / folder.name
        target_ann_subdir.mkdir(parents=True, exist_ok=True)

        image_files = [
            p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        for img_path in tqdm(image_files, desc=f"Gán nhãn {denom_name} VND ({folder.name})"):
            img = cv2.imread(str(img_path))
            if img is None:
                review_records.append(
                    {"image_path": str(img_path.relative_to(PROJECT_ROOT)), "reason": "corrupt_image"}
                )
                continue

            bbox, is_confident = detect_single_banknote_bbox(img)
            txt_path = target_ann_subdir / f"{img_path.stem}.txt"
            txt_path.write_text(format_yolo_line(class_id, bbox), encoding="utf-8")

            total_processed += 1
            if is_confident:
                confident_count += 1
            else:
                review_records.append(
                    {
                        "image_path": str(img_path.relative_to(PROJECT_ROOT)),
                        "label_path": str(txt_path.relative_to(PROJECT_ROOT)),
                        "denomination": denom_name,
                        "reason": "low_contrast_fallback_box",
                    }
                )

            # Lưu ảnh xem trước nếu bật --save-preview (hoặc lưu toàn bộ ca fallback để dễ kiểm tra)
            if save_preview or not is_confident:
                h, w = img.shape[:2]
                xc, yc, bw, bh = bbox
                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)
                color = (0, 255, 0) if is_confident else (0, 0, 255)
                vis = img.copy()
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    vis,
                    f"{denom_name} ({'AUTO' if is_confident else 'CHECK'})",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )
                out_vis = preview_dir / folder.name
                out_vis.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_vis / img_path.name), vis)

    # Xuất danh sách các ca cần kiểm duyệt thủ công
    review_csv = ann_dir / "review_needed.csv"
    with open(review_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "label_path", "denomination", "reason"]
        )
        writer.writeheader()
        writer.writerows(review_records)

    print("\n" + "=" * 60)
    print(f"HOÀN TẤT GÁN NHÃN BÁN TỰ ĐỘNG:")
    print(f"- Tổng số ảnh đã xử lý : {total_processed}")
    print(f"- Tự động khoanh chuẩn : {confident_count} ({confident_count / max(1, total_processed) * 100:.1f}%)")
    print(f"- Cần duyệt thủ công   : {len(review_records)} ảnh (xem tại {review_csv.relative_to(PROJECT_ROOT)})")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tự động sinh nhãn Bounding Box chuẩn YOLO từ ảnh v1.")
    parser.add_argument(
        "--save-preview",
        action="store_true",
        help="Lưu ảnh đã vẽ khung bao cho toàn bộ dataset (mặc định chỉ lưu các ca cần duyệt).",
    )
    args = parser.parse_args()
    run_auto_labeling(save_preview=args.save_preview)