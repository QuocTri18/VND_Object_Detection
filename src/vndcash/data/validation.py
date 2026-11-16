"""[STACK 01 - Nguyễn Đức Thịnh] Kiểm định chất lượng nhãn YOLO & dữ liệu.

Input:
    - image_dir (Path): Thư mục chứa ảnh.
    - label_dir (Path): Thư mục chứa tệp nhãn .txt chuẩn YOLO.
Output:
    - validate_yolo_annotations(...) -> dict: Báo cáo số lượng lỗi (thiếu file nhãn,
      class_id ngoài [0..8], tọa độ x_c, y_c, w, h vượt ngoài [0.0, 1.0]).
"""
