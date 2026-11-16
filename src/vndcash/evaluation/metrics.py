"""[STACK 03 - Nguyễn Trường Tân] Đánh giá mô hình trên tập Frozen Test.

Input:
    - weights_path (Path): Đường dẫn best.pt.
    - data_yaml (Path): Đường dẫn configs/vndcash_dataset.yaml.
Output:
    - evaluate_detector(...) -> dict: Trả về mAP@50, mAP@50-95, Precision, Recall,
      Latency (ms/ảnh) và FPS trên CPU.
"""
