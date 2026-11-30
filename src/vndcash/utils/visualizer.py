"""[STACK 04 - Nguyễn Quốc Trị] Vẽ nhiều Bounding Box, nhãn mệnh giá & bảng tổng tiền lên khung hình.

Input:
    - frame (np.ndarray), processed_result (dict).
Output:
    - draw_detections(frame, processed_result) -> np.ndarray: Khung hình đã vẽ HUD trực quan.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np

# Bảng màu BGR phân biệt trực quan cho 9 mệnh giá (class_id 0 -> 8)
DENOM_BGR_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (143, 86, 140),    # 1.000 VND   - Tím nhạt
    1: (60, 90, 150),     # 2.000 VND   - Nâu sẫm
    2: (200, 120, 40),    # 5.000 VND   - Xanh dương đậm
    3: (45, 175, 225),    # 10.000 VND  - Vàng nâu
    4: (215, 165, 30),    # 20.000 VND  - Xanh lơ sáng
    5: (130, 65, 215),    # 50.000 VND  - Hồng tím
    6: (75, 175, 60),     # 100.000 VND - Xanh lá
    7: (40, 110, 240),    # 200.000 VND - Đỏ cam
    8: (185, 155, 20),    # 500.000 VND - Xanh ngọc đậm
}


def _format_vnd(value: int | str) -> str:
    """Định dạng số nguyên thành chuỗi phân tách hàng nghìn (vd. 50000 -> 50,000)."""
    return f"{int(value):,}"


def draw_detections(
    frame: np.ndarray,
    processed_result: Dict[str, Any],
    show_hud: bool = True,
) -> np.ndarray:
    """Vẽ các Bounding Box hợp lệ và bảng tổng tiền (HUD) lên bản sao khung hình.

    Args:
        frame: Ảnh BGR gốc từ OpenCV.
        processed_result: Dictionary đầu ra từ process_detections().
        show_hud: Có vẽ bảng tổng tiền ở góc trên bên trái hay không.

    Returns:
        Khung hình BGR mới đã được vẽ chú thích trực quan.
    """
    if frame is None or not isinstance(frame, np.ndarray):
        raise ValueError("Khung hình đầu vào không hợp lệ.")

    canvas = frame.copy()
    h, w = canvas.shape[:2]

    thickness = max(2, int(round(min(h, w) / 320.0)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, min(h, w) / 1100.0)

    valid_notes = processed_result.get("valid_notes", [])
    total_amount = int(processed_result.get("total_amount", 0))
    counts_by_denom = processed_result.get("counts_by_denom", {})

    # 1. Vẽ từng Bounding Box và nhãn mệnh giá
    for note in valid_notes:
        x1, y1, x2, y2 = [int(round(v)) for v in note["bbox"]]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        class_id = int(note["class_id"])
        color = DENOM_BGR_COLORS.get(class_id, (0, 220, 0))
        denom_label = f"{_format_vnd(note['class_name'])} VND"
        conf_pct = f"{float(note['confidence']) * 100:.1f}%"

        track_id = note.get("track_id")
        if track_id is not None:
            text = f"#{track_id} | {denom_label} ({conf_pct})"
        else:
            text = f"{denom_label} ({conf_pct})"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        pad = 5
        # Đặt nhãn phía trên box; nếu sát mép trên thì đẩy vào bên trong box
        label_top = y1 - th - pad * 2
        if label_top < 0:
            label_top = y1
        label_bottom = min(h - 1, label_top + th + pad * 2)
        label_right = min(w - 1, x1 + tw + pad * 2)

        cv2.rectangle(canvas, (x1, label_top), (label_right, label_bottom), color, -1)
        cv2.putText(
            canvas,
            text,
            (x1 + pad, label_bottom - pad - baseline // 2),
            font,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    # 2. Vẽ bảng tổng hợp Cash Counter (HUD) ở góc trên bên trái
    if show_hud:
        hud_lines = [
            f"TONG TIEN: {_format_vnd(total_amount)} VND",
            f"So to hop le: {len(valid_notes)}",
        ]
        for denom_str, count in counts_by_denom.items():
            hud_lines.append(f"  - {_format_vnd(denom_str)} VND x {count}")

        hud_scale = max(0.55, min(h, w) / 1000.0)
        line_heights = []
        max_line_w = 0
        for idx, line in enumerate(hud_lines):
            scale = hud_scale * (1.12 if idx == 0 else 0.92)
            weight = 2 if idx == 0 else 1
            (lw, lh), _ = cv2.getTextSize(line, font, scale, weight)
            max_line_w = max(max_line_w, lw)
            line_heights.append((lh, scale, weight))

        margin = 12
        padding = 12
        line_gap = 8
        box_w = min(w - margin * 2, max_line_w + padding * 2)
        box_h = (
            padding * 2
            + sum(lh for lh, _, _ in line_heights)
            + line_gap * (len(hud_lines) - 1)
        )

        # Đặt HUD ở góc ít đè lên tờ tiền (kể cả dải nhãn phía trên box) nhất; hòa thì ưu tiên góc trên trái
        label_h = cv2.getTextSize("0", font, font_scale, thickness)[0][1] + 10

        def _overlaps(corner: tuple) -> int:
            x0, y0 = corner
            return sum(
                1 for n in valid_notes
                if n["bbox"][0] < x0 + box_w and n["bbox"][2] > x0
                and n["bbox"][1] - label_h < y0 + box_h and n["bbox"][3] > y0
            )

        hud_x, hud_y = min(
            [(margin, margin), (w - margin - box_w, margin),
             (margin, h - margin - box_h), (w - margin - box_w, h - margin - box_h)],
            key=_overlaps,
        )

        # Nền bán trong suốt tối màu để chữ luôn nổi bật trên mọi phông nền
        overlay = canvas.copy()
        cv2.rectangle(
            overlay,
            (hud_x, hud_y),
            (hud_x + box_w, hud_y + box_h),
            (25, 25, 25),
            -1,
        )
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        cv2.rectangle(
            canvas,
            (hud_x, hud_y),
            (hud_x + box_w, hud_y + box_h),
            (0, 215, 255),
            2,
        )

        cur_y = hud_y + padding
        for idx, (line, (lh, scale, weight)) in enumerate(zip(hud_lines, line_heights)):
            cur_y += lh
            text_color = (0, 230, 255) if idx == 0 else (240, 240, 240)
            cv2.putText(
                canvas,
                line,
                (hud_x + padding, cur_y),
                font,
                scale,
                text_color,
                weight,
                cv2.LINE_AA,
            )
            cur_y += line_gap

    return canvas