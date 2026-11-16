"""[STACK 01 - Nguyễn Đức Thịnh] Gán nhãn Bounding Box bán tự động cho tập ảnh đơn v1.

Sử dụng xử lý ảnh hình thái học (OpenCV Contours + Saturation/Edge Fusion) để phát hiện
vùng chứa tờ tiền trong các thư mục mệnh giá đã phân loại sẵn từ v1, xuất ra chuẩn YOLO:
<class_id> <x_center> <y_center> <width> <height> (chuẩn hóa về [0.0, 1.0]).
"""

from pathlib import Path
from typing import Tuple
import cv2
import numpy as np


def detect_single_banknote_bbox(
    image_bgr: np.ndarray,
    min_area_ratio: float = 0.12,
    max_area_ratio: float = 0.96,
    pad_ratio: float = 0.015,
) -> Tuple[Tuple[float, float, float, float], bool]:
    """Tự động tìm hộp bao (x_center, y_center, width, height) của 1 tờ tiền trong ảnh.

    Args:
        image_bgr: Ảnh đọc từ cv2.imread (BGR).
        min_area_ratio: Tỷ lệ diện tích tối thiểu của tờ tiền so với khung ảnh.
        max_area_ratio: Tỷ lệ diện tích tối đa (tránh nhận nhầm toàn bộ viền ảnh).
        pad_ratio: Tỷ lệ nới rộng viền an toàn (1.5%) để không cắt lẹm mép tiền.

    Returns:
        ((x_center, y_center, width, height), is_confident_box):
        Nếu không tìm được đường viền đạt chuẩn, trả về hộp mặc định (0.5, 0.5, 0.90, 0.90)
        kèm cờ is_confident_box=False để đưa vào danh sách cần kiểm duyệt thủ công.
    """
    h, w = image_bgr.shape[:2]
    img_area = float(h * w)

    # 1. Kết hợp kênh độ xám và kênh bão hòa màu (S trong HSV) để tách tiền polymer khỏi nền
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]

    blurred_gray = cv2.GaussianBlur(gray, (5, 5), 0)
    blurred_sat = cv2.GaussianBlur(sat, (5, 5), 0)

    # 2. Phát hiện biên Canny + Phân ngưỡng Otsu trên kênh bão hòa
    edges = cv2.Canny(blurred_gray, threshold1=35, threshold2=120)
    _, sat_thresh = cv2.threshold(blurred_sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    combined = cv2.bitwise_or(edges, sat_thresh)

    # 3. Phép đóng hình thái học (Morphological Closing) để lấp đầy chi tiết bên trong tờ tiền
    kernel_size = max(15, int(min(h, w) * 0.04) | 1)  # Đảm bảo số lẻ
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 4. Tìm các đường viền ngoài cùng
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_rect = None
    best_area = 0.0

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        rect_area = float(bw * bh)
        area_ratio = rect_area / img_area

        if not (min_area_ratio <= area_ratio <= max_area_ratio):
            continue

        # Kiểm tra tỷ lệ khung hình hợp lý của tờ tiền (nằm ngang hoặc dựng dọc)
        aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
        if not (1.15 <= aspect <= 3.2):
            continue

        if rect_area > best_area:
            best_area = rect_area
            best_rect = (x, y, bw, bh)

    # 5. Nếu tìm thấy hộp bao hợp lệ -> Chuẩn hóa về hệ tọa độ YOLO [0, 1]
    if best_rect is not None:
        x, y, bw, bh = best_rect
        pad_x = int(bw * pad_ratio)
        pad_y = int(bh * pad_ratio)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)

        x_center = ((x1 + x2) / 2.0) / w
        y_center = ((y1 + y2) / 2.0) / h
        norm_w = (x2 - x1) / float(w)
        norm_h = (y2 - y1) / float(h)

        return (
            round(x_center, 6),
            round(y_center, 6),
            round(norm_w, 6),
            round(norm_h, 6),
        ), True

    # Fallback: Đánh dấu cần review thủ công
    return (0.500000, 0.500000, 0.900000, 0.900000), False


def format_yolo_line(class_id: int, bbox: Tuple[float, float, float, float]) -> str:
    """Định dạng 1 dòng nhãn chuẩn YOLOv11."""
    xc, yc, bw, bh = bbox
    return f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n"