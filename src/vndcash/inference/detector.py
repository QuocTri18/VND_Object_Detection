"""[STACK 04 - Nguyễn Quốc Trị] Wrapper suy luận đa tờ tiền bằng YOLOv11.

Input:
    - frame (np.ndarray): Khung hình BGR từ OpenCV hoặc ảnh tĩnh.
Output:
    - BanknoteDetector.predict(frame, use_tracking=True) -> list[dict]:
      Mỗi phần tử gồm {'bbox': [x1, y1, x2, y2], 'class_id': int, 'class_name': str,
      'confidence': float, 'track_id': int | None}.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from src.vndcash import CLASS_NAMES
from src.vndcash.models.detector_factory import load_vndcash_detector
from src.vndcash.utils.config import load_yaml
from src.vndcash.utils.paths import PROJECT_ROOT


class BanknoteDetector:
    """Bộ phát hiện đa tờ tiền giấy Việt Nam sử dụng YOLOv11."""

    def __init__(
        self,
        weights_path: Union[str, Path] = "artifacts/runs/yolo11n_vndcash/weights/best.pt",
        imgsz: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        tracker_type: str = "bytetrack.yaml",
        device: Optional[str] = None,
    ) -> None:
        """Khởi tạo detector từ tệp trọng số best.pt đã huấn luyện.

        Lưu ý: conf_threshold ở tầng detector nên để ở mức nền (mặc định 0.25)
        để tầng postprocess.py thực hiện lọc Confidence Gate (>= 0.80) chính thức.
        """
        self.weights_path = Path(weights_path)
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.tracker_type = tracker_type
        self.device = device

        self.model = load_vndcash_detector(self.weights_path)

    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Path] = PROJECT_ROOT / "configs" / "inference.yaml",
        weights_override: Optional[Union[str, Path]] = None,
        raw_conf_threshold: float = 0.25,
        device: Optional[str] = None,
    ) -> "BanknoteDetector":
        """Khởi tạo BanknoteDetector từ tệp cấu hình YAML."""
        cfg_file = Path(config_path)
        if not cfg_file.is_absolute():
            cfg_file = (PROJECT_ROOT / cfg_file).resolve()

        cfg = load_yaml(cfg_file)
        model_cfg = cfg.get("model", {})
        tracking_cfg = cfg.get("tracking", {})

        weights = weights_override or model_cfg.get(
            "weights_path", "artifacts/runs/yolo11n_vndcash/weights/best.pt"
        )
        return cls(
            weights_path=weights,
            imgsz=int(model_cfg.get("imgsz", 640)),
            conf_threshold=float(raw_conf_threshold),
            iou_threshold=float(model_cfg.get("iou_threshold", 0.45)),
            tracker_type=str(tracking_cfg.get("tracker_type", "bytetrack.yaml")),
            device=device,
        )

    def predict(
        self,
        frame: np.ndarray,
        use_tracking: bool = True,
        conf_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Chạy suy luận phát hiện nhiều tờ tiền trên 1 khung hình BGR.

        Args:
            frame: Ảnh đầu vào định dạng NumPy BGR (H, W, 3).
            use_tracking: True để bật ByteTrack (video/camera), False cho ảnh tĩnh.
            conf_threshold: Ngưỡng lọc thô tùy chọn ghi đè mặc định.

        Returns:
            Danh sách các đối tượng phát hiện được theo schema chuẩn Stack 04.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Khung hình đầu vào (frame) không hợp lệ hoặc rỗng.")

        conf = self.conf_threshold if conf_threshold is None else float(conf_threshold)

        common_kwargs: Dict[str, Any] = {
            "source": frame,
            "imgsz": self.imgsz,
            "conf": conf,
            "iou": self.iou_threshold,
            # NMS không phân biệt lớp: 1 tờ tiền chỉ giữ 1 nhãn, tránh cùng tờ ra cả
            # "1000" lẫn "2000" rồi bị cộng tiền 2 lần khi có nhiều tờ trong khung.
            "agnostic_nms": True,
            "verbose": False,
        }
        if self.device is not None:
            common_kwargs["device"] = self.device

        if use_tracking:
            results = self.model.track(
                persist=True,
                tracker=self.tracker_type,
                **common_kwargs,
            )
        else:
            results = self.model.predict(**common_kwargs)

        detections: List[Dict[str, Any]] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            coords = box.xyxy[0].tolist()
            bbox = [round(float(c), 2) for c in coords]
            class_id = int(box.cls[0].item())
            confidence = round(float(box.conf[0].item()), 4)

            track_id: Optional[int] = None
            if use_tracking and box.id is not None:
                track_id = int(box.id[0].item())

            detections.append(
                {
                    "bbox": bbox,
                    "class_id": class_id,
                    "class_name": CLASS_NAMES[class_id],
                    "confidence": confidence,
                    "track_id": track_id,
                }
            )

        return detections