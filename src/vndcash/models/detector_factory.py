"""[STACK 02 - Tô Quang Dũng] Khởi tạo kiến trúc YOLOv11n / YOLOv11s.

Input:
    - weights_path (str): Tên mô hình pretrained ('yolo11n.pt', 'yolo11s.pt') hoặc checkpoint.
Output:
    - create_yolo_detector(weights_path: str) -> ultralytics.YOLO: Đối tượng mô hình sẵn sàng train/eval.
"""
