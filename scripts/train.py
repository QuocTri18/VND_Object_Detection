"""[STACK 02 - CLI] Chạy huấn luyện YOLOv11: python scripts/train.py --config configs/yolo11n.yaml

Ví dụ:
    # Huấn luyện đầy đủ 2 mô hình đối chứng (GPU tự nhận nếu có)
    python scripts/train.py --config configs/yolo11n.yaml configs/yolo11s.yaml

    # Smoke test nhanh trên CPU (1 epoch, 5% dữ liệu)
    python scripts/train.py --config configs/yolo11n.yaml --epochs 1 --fraction 0.05 --device cpu

Kết quả: artifacts/runs/<run_name>/weights/best.pt (+ results.csv, biểu đồ, train_summary.json).
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Đảm bảo log tiếng Việt không lỗi trên console Windows
for _stream in (sys.stdout, sys.stderr):
    if _stream and _stream.encoding and _stream.encoding.lower() != "utf-8":
        _stream.reconfigure(encoding="utf-8")

from src.vndcash.training.yolo_trainer import resolve_project_path, train_yolo_model
from src.vndcash.utils.config import load_yaml
from src.vndcash.utils.logger import get_logger

logger = get_logger("train")

OVERRIDE_KEYS = ("epochs", "batch", "imgsz", "device", "workers", "fraction", "patience", "cache")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Đọc tham số dòng lệnh."""
    parser = argparse.ArgumentParser(description="Huấn luyện YOLOv11 cho VNDCash (Stack 02).")
    parser.add_argument("--config", nargs="+", default=["configs/yolo11n.yaml"],
                        help="Một hoặc nhiều tệp cấu hình (chạy lần lượt).")
    parser.add_argument("--epochs", type=int, help="Ghi đè training.epochs")
    parser.add_argument("--batch", type=int, help="Ghi đè training.batch (-1 = tự chọn theo VRAM)")
    parser.add_argument("--imgsz", type=int, help="Ghi đè training.imgsz")
    parser.add_argument("--patience", type=int, help="Ghi đè training.patience (early stopping)")
    parser.add_argument("--device", type=str, help="'cpu', '0', '0,1'... (mặc định: tự nhận GPU)")
    parser.add_argument("--workers", type=int, help="Số tiến trình nạp dữ liệu")
    parser.add_argument("--fraction", type=float, help="Tỷ lệ tập train dùng (smoke test)")
    parser.add_argument("--cache", choices=["ram", "disk"], help="Cache ảnh để train nhanh hơn")
    return parser.parse_args(argv)


def collect_overrides(args: argparse.Namespace) -> Dict[str, object]:
    """Lấy các tham số ghi đè người dùng truyền vào (bỏ qua giá trị None)."""
    return {key: getattr(args, key) for key in OVERRIDE_KEYS if getattr(args, key) is not None}


def main(argv: Optional[List[str]] = None) -> List[Path]:
    """Huấn luyện lần lượt từng cấu hình, trả về danh sách best.pt."""
    args = parse_args(argv)
    overrides = collect_overrides(args)
    results: List[Path] = []

    for config_arg in args.config:
        config_path = resolve_project_path(config_arg)
        if not config_path.is_file():
            raise SystemExit(f"Không tìm thấy tệp cấu hình: {config_path}")
        logger.info("Cấu hình: %s | ghi đè: %s", config_path, overrides or "không")
        best_pt = train_yolo_model(load_yaml(config_path), overrides=overrides)
        results.append(best_pt)

    for best_pt in results:
        logger.info("best.pt -> %s", best_pt)
    return results


if __name__ == "__main__":
    main()
