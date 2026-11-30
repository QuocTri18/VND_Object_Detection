"""[STACK 03 - CLI] Đánh giá YOLOv11 trên tập Frozen Test, so sánh n vs s và phân tích lỗi.

Ví dụ:
    # Đánh giá chính thức 2 mô hình đối chứng trên CPU + phân tích lỗi ở ngưỡng 0.80
    python scripts/evaluate.py \
        --weights artifacts/runs/yolo11n_vndcash/weights/best.pt artifacts/runs/yolo11s_vndcash/weights/best.pt \
        --error-analysis

    # Smoke test nhanh: chỉ mAP, đo tốc độ trên 10 ảnh
    python scripts/evaluate.py --latency-images 10

Kết quả (artifacts/reports/evaluation/):
    <run>/metrics.json, <run>/ultralytics_val/ (PR curve, confusion matrix của Ultralytics),
    <run>/errors/ (error_cases.csv, per_image.csv, confusion_matrix.png, images/),
    model_comparison.csv, model_comparison.md
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Đảm bảo log tiếng Việt không lỗi trên console Windows
for _stream in (sys.stdout, sys.stderr):
    if _stream and _stream.encoding and _stream.encoding.lower() != "utf-8":
        _stream.reconfigure(encoding="utf-8")

from src.vndcash.evaluation.metrics import (
    DEFAULT_DATA_YAML,
    DEFAULT_LATENCY_IMAGES,
    DEFAULT_OUTPUT_DIR,
    compare_models,
    evaluate_detector,
)
from src.vndcash.training.yolo_trainer import resolve_project_path
from src.vndcash.utils.logger import get_logger

logger = get_logger("evaluate")

DEFAULT_WEIGHTS = ["artifacts/runs/yolo11s_vnd_merged/weights/best.pt"]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đánh giá YOLOv11 VNDCash trên tập Frozen Test.")
    parser.add_argument("--weights", nargs="+", default=DEFAULT_WEIGHTS,
                        help="Một hoặc nhiều best.pt (mỗi tệp là một mô hình để so sánh)")
    parser.add_argument("--data", default=DEFAULT_DATA_YAML, help="Dataset YAML")
    parser.add_argument("--split", default="test", choices=["test", "val"],
                        help="test = đánh giá chính thức; val = tinh chỉnh tham số")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="Batch khi tính mAP")
    parser.add_argument("--device", default="cpu", help="'cpu' (mặc định, FPS mục tiêu) hoặc '0'")
    parser.add_argument("--latency-images", type=int, default=DEFAULT_LATENCY_IMAGES,
                        help="Số ảnh dùng đo tốc độ batch 1 (0 = bỏ qua)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR, help="Thư mục báo cáo")
    parser.add_argument("--error-analysis", action="store_true",
                        help="Xuất ca lỗi (sai mệnh giá / báo thừa / bỏ sót) ở ngưỡng --conf")
    parser.add_argument("--conf", type=float, default=0.50, help="Ngưỡng vận hành khi phân tích lỗi (= configs/inference.yaml)")
    parser.add_argument("--iou-match", type=float, default=0.5, help="IoU tối thiểu để coi là khớp")
    parser.add_argument("--no-plots", action="store_true", help="Không lưu biểu đồ của Ultralytics")
    return parser.parse_args(argv)


def write_comparison(results: List[Dict[str, Any]], output_dir: Path) -> Path:
    """Ghi model_comparison.csv và bảng Markdown để dán vào docs/experiment_protocol.md."""
    table = compare_models(results)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "model_comparison.csv")

    headers = ["Mô hình", "mAP@50", "mAP@50-95", "Precision", "Recall", "Latency (ms)", "FPS"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for run_name, row in table.iterrows():
        cells = [run_name] + ["—" if row[k] is None or row[k] != row[k] else str(row[k]) for k in table.columns]
        lines.append("| " + " | ".join(cells) + " |")
    md_path = output_dir / "model_comparison.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def main(argv: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    args = parse_args(argv)
    weights_list = [resolve_project_path(w) for w in args.weights]
    missing = [str(w) for w in weights_list if not w.is_file()]
    if missing:
        logger.error("Không tìm thấy trọng số: %s. Hãy chạy scripts/train.py hoặc lấy best.pt từ Stack 02.",
                     missing)
        raise SystemExit(1)

    output_dir = resolve_project_path(args.output)
    results = []
    for weights in weights_list:
        result = evaluate_detector(
            weights, data_yaml=args.data, split=args.split, imgsz=args.imgsz, batch=args.batch,
            device=args.device, latency_images=args.latency_images, output_dir=output_dir,
            plots=not args.no_plots,
        )
        if args.error_analysis:
            from src.vndcash.evaluation.error_analysis import export_error_cases

            dataset_root = Path(_dataset_root(output_dir / result["run_name"] / "dataset_resolved.yaml"))
            result["error_analysis"] = export_error_cases(
                weights, dataset_root / "images" / args.split, output_dir / result["run_name"] / "errors",
                labels_dir=dataset_root / "labels" / args.split, conf=args.conf,
                iou_threshold=args.iou_match, imgsz=args.imgsz, device=args.device,
            )
        results.append(result)

    md_path = write_comparison(results, output_dir)
    print(md_path.read_text(encoding="utf-8"))
    logger.info("Đã ghi báo cáo vào %s", output_dir)
    return results


def _dataset_root(resolved_yaml: Path) -> str:
    import yaml

    with open(resolved_yaml, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["path"]


if __name__ == "__main__":
    main()
