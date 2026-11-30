"""[STACK 04 - CLI] Xuất mô hình best.pt sang định dạng ONNX vào artifacts/exported_models/.

(Theo checklist: hạng mục Stack206.)

Ví dụ:
    python scripts/export_model.py
    python scripts/export_model.py --weights artifacts/runs/yolo11s_vndcash/weights/best.pt \
        --output artifacts/exported_models/yolo11s_best.onnx

Sau khi xuất, script chạy thử ONNX bằng onnxruntime và so khớp đầu ra với mô hình PyTorch.
"""

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Đảm bảo log tiếng Việt không lỗi trên console Windows
for _stream in (sys.stdout, sys.stderr):
    if _stream and _stream.encoding and _stream.encoding.lower() != "utf-8":
        _stream.reconfigure(encoding="utf-8")

import numpy as np

from src.vndcash.models.detector_factory import load_vndcash_detector
from src.vndcash.training.yolo_trainer import resolve_project_path
from src.vndcash.utils.logger import get_logger

logger = get_logger("export_model")

DEFAULT_WEIGHTS = "artifacts/runs/yolo11s_vnd_merged/weights/best.pt"
DEFAULT_OUTPUT = "artifacts/exported_models/best.onnx"
DEFAULT_OPSET = 12
ATOL = 1e-2  # sai số tuyệt đối cho phép (điểm số lớp trong [0, 1])
RTOL = 1e-3  # sai số tương đối cho phép (tọa độ box theo pixel, tới ~640)


def export_to_onnx(
    weights: Path,
    output: Path,
    imgsz: int = 640,
    opset: int = DEFAULT_OPSET,
    dynamic: bool = False,
    simplify: bool = True,
) -> Path:
    """Xuất best.pt sang ONNX và chép tới ``output``.

    Raises:
        FileNotFoundError: Không có best.pt.
        RuntimeError: Ultralytics không sinh ra tệp .onnx.
    """
    model = load_vndcash_detector(weights)
    exported = model.export(format="onnx", imgsz=imgsz, opset=opset,
                            dynamic=dynamic, simplify=simplify, device="cpu")
    exported_path = Path(str(exported))
    if not exported_path.is_file():
        raise RuntimeError(f"Xuất ONNX thất bại, không thấy tệp {exported_path}.")

    output.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != output.resolve():
        shutil.copy2(exported_path, output)
    return output


def verify_onnx(onnx_path: Path, weights: Path, imgsz: int = 640) -> float:
    """Chạy ONNX bằng onnxruntime trên ảnh ngẫu nhiên, so với PyTorch; trả về sai số lớn nhất.

    Raises:
        RuntimeError: Sai khác kích thước đầu ra hoặc sai số vượt ``ATOL + RTOL * |PyTorch|``.
    """
    import onnxruntime as ort
    import torch

    rng = np.random.default_rng(0)
    dummy = rng.random((1, 3, imgsz, imgsz), dtype=np.float32)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = session.run(None, {session.get_inputs()[0].name: dummy})[0]

    torch_model = load_vndcash_detector(weights).model.float().eval()
    with torch.no_grad():
        torch_out = torch_model(torch.from_numpy(dummy))
    torch_out = (torch_out[0] if isinstance(torch_out, (list, tuple)) else torch_out).numpy()

    if onnx_out.shape != torch_out.shape:
        raise RuntimeError(f"Kích thước đầu ra lệch: ONNX {onnx_out.shape} vs PyTorch {torch_out.shape}.")
    max_diff = float(np.abs(onnx_out - torch_out).max())
    if not np.allclose(onnx_out, torch_out, atol=ATOL, rtol=RTOL):
        raise RuntimeError(f"ONNX lệch PyTorch quá ngưỡng (atol={ATOL}, rtol={RTOL}): {max_diff:.4g}.")
    return max_diff


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Đọc tham số dòng lệnh."""
    parser = argparse.ArgumentParser(description="Xuất YOLOv11 best.pt sang ONNX.")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Đường dẫn best.pt")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Đường dẫn tệp .onnx đích")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument("--dynamic", action="store_true", help="Cho phép batch/kích thước ảnh động")
    parser.add_argument("--no-simplify", action="store_true", help="Tắt onnxslim")
    parser.add_argument("--skip-verify", action="store_true", help="Bỏ bước so khớp onnxruntime")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> Path:
    """Xuất và (mặc định) kiểm chứng tệp ONNX."""
    args = parse_args(argv)
    weights = resolve_project_path(args.weights)
    output = resolve_project_path(args.output)
    if not weights.is_file():
        raise SystemExit(f"Không tìm thấy {weights}. Hãy chạy scripts/train.py trước.")

    onnx_path = export_to_onnx(weights, output, imgsz=args.imgsz, opset=args.opset,
                               dynamic=args.dynamic, simplify=not args.no_simplify)
    size_mb = onnx_path.stat().st_size / 1024 / 1024
    logger.info("Đã xuất ONNX: %s (%.1f MB)", onnx_path, size_mb)

    if not args.skip_verify:
        max_diff = verify_onnx(onnx_path, weights, imgsz=args.imgsz)
        logger.info("Kiểm chứng onnxruntime OK: sai số lớn nhất so với PyTorch = %.2e", max_diff)
    return onnx_path


if __name__ == "__main__":
    main()
