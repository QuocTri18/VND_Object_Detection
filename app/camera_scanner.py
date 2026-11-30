"""[STACK 05 - App] Ứng dụng Camera thời gian thực (ByteTrack + Cash Counter + Giọng đọc tiếng Việt).

Cách chạy:
    python app/camera_scanner.py
    python app/camera_scanner.py --camera 0 --weights artifacts/runs/yolo11n_vndcash/weights/best.pt

Phím tắt điều khiển trên cửa sổ Camera:
    - 'q' hoặc ESC : Thoát ứng dụng
    - 'm'          : Bật / Tắt giọng đọc tiếng Việt (Mute/Unmute)
    - 'r'          : Đọc lại tổng số tiền hiện tại ngay lập tức
    - 's'          : Lưu ảnh chụp màn hình hiện tại vào artifacts/figures/predictions/
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Đảm bảo hiển thị tiếng Việt có dấu trên Console Windows
for _stream in (sys.stdout, sys.stderr):
    if _stream and _stream.encoding and _stream.encoding.lower() != "utf-8":
        _stream.reconfigure(encoding="utf-8")

from src.vndcash import CLASS_NAMES
from src.vndcash.inference import (
    BanknoteDetector,
    VietnameseAudioPlayer,
    process_detections,
)
from src.vndcash.utils import draw_detections, get_logger, load_yaml

logger = get_logger("camera_scanner")

DEFAULT_CONFIG = "configs/inference.yaml"


class _FallbackSlidingWindowStabilizer:
    """Bộ ổn định nhãn cửa sổ trượt 5 khung hình dự phòng khi Stack 03 (tracker.py) chưa triển khai."""

    def __init__(self, window_size: int = 5, min_votes: int = 3) -> None:
        self.window_size = max(1, int(window_size))
        self.min_votes = max(1, int(min_votes))
        self._history: Dict[int, Deque[int]] = {}
        self._missing_frames: Dict[int, int] = {}

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        active_ids = set()
        stabilized: List[Dict[str, Any]] = []

        for det in detections:
            tid = det.get("track_id")
            if tid is None:
                stabilized.append(det)
                continue

            active_ids.add(tid)
            self._missing_frames[tid] = 0
            buf = self._history.setdefault(tid, deque(maxlen=self.window_size))
            buf.append(int(det["class_id"]))

            voted_cls, votes = Counter(buf).most_common(1)[0]
            if votes >= self.min_votes:
                updated = dict(det)
                updated["class_id"] = voted_cls
                updated["class_name"] = CLASS_NAMES[voted_cls]
                stabilized.append(updated)

        # Dọn dẹp các track_id đã biến mất quá 15 khung hình
        for tid in list(self._history.keys()):
            if tid not in active_ids:
                self._missing_frames[tid] = self._missing_frames.get(tid, 0) + 1
                if self._missing_frames[tid] > 15:
                    self._history.pop(tid, None)
                    self._missing_frames.pop(tid, None)

        return stabilized


def _create_stabilizer(window_size: int, min_votes: int) -> Any:
    """Ưu tiên dùng TemporalStabilizer từ Stack 03 nếu đã cài đặt; ngược lại dùng bản dự phòng."""
    try:
        from src.vndcash.inference.tracker import TemporalStabilizer  # type: ignore

        logger.info("Đã kích hoạt TemporalStabilizer từ Stack 03 (window=%d, min_votes=%d).", window_size, min_votes)
        return TemporalStabilizer(window_size=window_size, min_votes=min_votes)
    except Exception:
        logger.info("Sử dụng bộ ổn định cửa sổ trượt tích hợp (window=%d, min_votes=%d).", window_size, min_votes)
        return _FallbackSlidingWindowStabilizer(window_size=window_size, min_votes=min_votes)


def _resolve_path(path_str: str | Path) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VNDCash v2 - Ứng dụng quét đa tờ tiền qua Camera thời gian thực."
    )
    parser.add_argument("--camera", type=int, default=0, help="Chỉ số Webcam (mặc định: 0)")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="Tệp cấu hình YAML")
    parser.add_argument("--weights", type=str, default=None, help="Ghi đè đường dẫn best.pt")
    parser.add_argument("--conf", type=float, default=None, help="Ghi đè ngưỡng Confidence Gate")
    parser.add_argument("--device", type=str, default=None, help="Thiết bị suy luận ('cpu', '0', ...)")
    parser.add_argument("--no-audio", action="store_true", help="Tắt phát giọng đọc tiếng Việt")
    return parser.parse_args(argv)


def run_camera_scanner(args: argparse.Namespace) -> None:
    config_path = _resolve_path(args.config)
    if not config_path.is_file():
        raise SystemExit(f"Không tìm thấy tệp cấu hình: {config_path}")

    cfg = load_yaml(config_path)
    model_cfg = cfg.get("model", {})
    tracking_cfg = cfg.get("tracking", {})

    conf_threshold = (
        float(args.conf)
        if args.conf is not None
        else float(model_cfg.get("conf_threshold", 0.80))
    )
    window_size = int(tracking_cfg.get("window_size", 5))
    min_votes = int(tracking_cfg.get("min_votes", 3))

    logger.info("Đang nạp mô hình YOLOv11 và khởi tạo ByteTrack...")
    detector = BanknoteDetector.from_config(
        config_path=config_path,
        weights_override=args.weights,
        raw_conf_threshold=min(0.25, conf_threshold),
        device=args.device,
    )
    stabilizer = _create_stabilizer(window_size=window_size, min_votes=min_votes)
    audio_player = VietnameseAudioPlayer.from_config(
        config_path=config_path,
        enable_playback=not args.no_audio,
    )
    is_muted = bool(args.no_audio)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        audio_player.close()
        raise SystemExit(f"Không thể mở Camera index {args.camera}. Hãy kiểm tra kết nối Webcam.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    window_name = "VNDCash v2 - Real-time Multi-Banknote Scanner"
    logger.info("Camera đã sẵn sàng! Nhấn 'q' để thoát | 'm' tắt/bật tiếng | 'r' đọc lại | 's' chụp ảnh.")

    prev_time = time.perf_counter()
    fps_smooth = 0.0
    capture_dir = PROJECT_ROOT / "artifacts" / "figures" / "predictions"

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                logger.warning("Mất tín hiệu khung hình từ Camera.")
                break

            # 1. Phát hiện đa tờ tiền kèm định danh ByteTrack
            raw_detections = detector.predict(frame, use_tracking=True)

            # 2. Ổn định nhãn qua cửa sổ trượt 5 khung hình
            stable_detections = stabilizer.update(raw_detections)

            # 3. Confidence Gate (>= 0.80) & Máy tính tiền (Cash Counter)
            result = process_detections(stable_detections, conf_threshold=conf_threshold)

            # 4. Kích hoạt giọng đọc tiếng Việt ngoại tuyến (chống spam tự động)
            if not is_muted:
                if result["total_amount"] > 0:
                    audio_player.speak_amount(
                        amount=result["total_amount"],
                        state_signature=result["state_signature"],
                    )
                else:
                    audio_player.reset_state()

            # 5. Vẽ khung bao & HUD tổng tiền
            vis_frame = draw_detections(frame, result, show_hud=True)

            # Tính và vẽ chỉ số FPS + trạng thái âm thanh ở góc phải trên
            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-5, now - prev_time)
            prev_time = now
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)

            h, w = vis_frame.shape[:2]
            audio_tag = "AUDIO: OFF (M)" if is_muted else "AUDIO: ON (M)"
            status_text = f"FPS: {fps_smooth:4.1f} | {audio_tag}"
            (sw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.putText(
                vis_frame,
                status_text,
                (max(12, w - sw - 16), 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 180) if not is_muted else (120, 120, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, vis_frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):  # 'q' hoặc ESC
                break
            elif key == ord("m"):
                is_muted = not is_muted
                logger.info("Trạng thái giọng đọc: %s", "TẮT" if is_muted else "BẬT")
            elif key == ord("r"):
                if result["total_amount"] > 0:
                    audio_player.speak_amount(
                        amount=result["total_amount"],
                        state_signature=result["state_signature"],
                        force=True,
                    )
            elif key == ord("s"):
                capture_dir.mkdir(parents=True, exist_ok=True)
                snap_path = capture_dir / f"cam_capture_{int(time.time())}.jpg"
                cv2.imwrite(str(snap_path), vis_frame)
                logger.info("Đã lưu ảnh chụp màn hình: %s", snap_path)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        audio_player.close()


if __name__ == "__main__":
    run_camera_scanner(parse_args())