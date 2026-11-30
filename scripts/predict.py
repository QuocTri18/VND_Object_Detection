"""[STACK 04 - CLI] Chạy nhận diện trên 1 ảnh tĩnh nhiều tờ tiền và lưu ảnh kết quả.

Ví dụ:
    python scripts/predict.py --image data/raw/multi_note/images/<ten_anh>.jpg
    python scripts/predict.py --image test.jpg --weights artifacts/runs/yolo11s_vndcash/weights/best.pt --conf 0.80
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Đảm bảo hiển thị tiếng Việt có dấu trên Console Windows
for _stream in (sys.stdout, sys.stderr):
    if _stream and _stream.encoding and _stream.encoding.lower() != "utf-8":
        _stream.reconfigure(encoding="utf-8")

from src.vndcash.inference import BanknoteDetector, process_detections
from src.vndcash.utils import draw_detections, get_logger, load_yaml

logger = get_logger("predict")

DEFAULT_CONFIG = "configs/inference.yaml"
DEFAULT_OUTPUT_DIR = "artifacts/figures/predictions"


def _resolve_path(path_str: str | Path) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Nhận diện đa mệnh giá tiền giấy Việt Nam trên ảnh tĩnh (Stack 04)."
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Đường dẫn tới ảnh đầu vào (.jpg, .png, ...)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG,
        help="Đường dẫn tệp cấu hình suy luận YAML (mặc định: configs/inference.yaml)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Ghi đè đường dẫn tệp trọng số best.pt (tùy chọn)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Ghi đè ngưỡng Confidence Gate (mặc định đọc từ inference.yaml, thường là 0.80)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Thiết bị suy luận ('cpu', '0', ...). Mặc định tự động.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Đường dẫn lưu ảnh kết quả (mặc định: artifacts/figures/predictions/<tên_ảnh>_pred.jpg)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Mở cửa sổ xem trực tiếp ảnh kết quả bằng OpenCV",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> Path:
    args = parse_args(argv)

    image_path = _resolve_path(args.image)
    if not image_path.is_file():
        raise SystemExit(f"Không tìm thấy ảnh đầu vào: {image_path}")

    config_path = _resolve_path(args.config)
    if not config_path.is_file():
        raise SystemExit(f"Không tìm thấy tệp cấu hình: {config_path}")

    cfg = load_yaml(config_path)
    conf_threshold = (
        float(args.conf)
        if args.conf is not None
        else float(cfg.get("model", {}).get("conf_threshold", 0.80))
    )

    frame = cv2.imread(str(image_path))
    if frame is None:
        raise SystemExit(f"Không thể giải mã tệp ảnh (ảnh hỏng hoặc sai định dạng): {image_path}")

    # 1. Khởi tạo Detector & chạy suy luận ảnh tĩnh (tắt ByteTrack)
    detector = BanknoteDetector.from_config(
        config_path=config_path,
        weights_override=args.weights,
        raw_conf_threshold=min(0.25, conf_threshold),
        device=args.device,
    )
    raw_detections = detector.predict(frame, use_tracking=False)

    # 2. Lọc Confidence Gate & tính tổng tiền (Cash Counter)
    result = process_detections(raw_detections, conf_threshold=conf_threshold)

    # 3. Vẽ khung bao & HUD tổng tiền
    vis_frame = draw_detections(frame, result, show_hud=True)

    # 4. Lưu ảnh kết quả
    if args.output:
        output_path = _resolve_path(args.output)
    else:
        output_path = (
            PROJECT_ROOT / DEFAULT_OUTPUT_DIR / f"{image_path.stem}_pred{image_path.suffix}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), vis_frame)

    # 5. In báo cáo kết quả ra Console
    print("\n" + "=" * 65)
    print(f"KẾT QUẢ NHẬN DIỆN ĐA TỜ TIỀN - VNDCash v2")
    print("=" * 65)
    print(f"- Ảnh đầu vào         : {image_path.name}")
    print(f"- Trọng số sử dụng    : {detector.weights_path.name}")
    print(f"- Ngưỡng tin cậy      : >= {conf_threshold * 100:.0f}% (Phát hiện thô: {len(raw_detections)} | Hợp lệ: {len(result['valid_notes'])})")
    print("-" * 65)

    if result["valid_notes"]:
        print("Chi tiết từng tờ tiền đạt ngưỡng:")
        for idx, note in enumerate(result["valid_notes"], 1):
            print(
                f"  {idx}. Mệnh giá: {int(note['class_name']):>7,} VND | "
                f"Độ tin cậy: {note['confidence'] * 100:5.1f}% | "
                f"BBox: {note['bbox']}"
            )
        print("-" * 65)
        print("Bảng kê theo mệnh giá:")
        for denom_str, count in result["counts_by_denom"].items():
            subtotal = int(denom_str) * count
            print(f"  + {int(denom_str):>7,} VND x {count} tờ = {subtotal:>9,} VND")
        print("-" * 65)
        print(f"TỔNG CỘNG             : {result['total_amount']:,} VND")
        print(f"Chuỗi đọc tiếng Việt  : \"{result['speech_text']}\"")
    else:
        print("Không có tờ tiền nào đạt ngưỡng tin cậy >= 80%.")

    print(f"- Ảnh kết quả đã lưu  : {output_path}")
    print("=" * 65 + "\n")

    if args.show:
        cv2.imshow("VNDCash v2 - Multi-Banknote Detection", vis_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return output_path


if __name__ == "__main__":
    main()