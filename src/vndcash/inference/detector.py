"""[STACK 04 - Nguyễn Quốc Trị] Wrapper suy luận đa tờ tiền bằng YOLOv11.

Input:
    - frame (np.ndarray): Khung hình BGR từ OpenCV hoặc ảnh tĩnh.
Output:
    - BanknoteDetector.predict(frame, use_tracking=True) -> list[dict]:
      Mỗi phần tử gồm {'bbox': [x1, y1, x2, y2], 'class_id': int, 'class_name': str,
      'confidence': float, 'track_id': int | None}.
"""
