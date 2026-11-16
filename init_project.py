"""Script khởi tạo toàn bộ cấu trúc cây thư mục và khung giao tiếp VNDCash v2 (YOLOv11).

Chạy một lần duy nhất tại thư mục gốc dự án để dựng khung cho 5 Stack.
An toàn: Không ghi đè các tệp hoặc dữ liệu đã tồn tại.
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# 1. Danh sách toàn bộ thư mục cần tạo
DIRECTORIES = [
    "assets/audio/denominations",
    "assets/audio/syllables",
    "configs",
    "data/raw/multi_note",
    "data/annotations",
    "data/metadata",
    "data/processed/yolo_dataset/images/train",
    "data/processed/yolo_dataset/images/val",
    "data/processed/yolo_dataset/images/test",
    "data/processed/yolo_dataset/labels/train",
    "data/processed/yolo_dataset/labels/val",
    "data/processed/yolo_dataset/labels/test",
    "notebooks",
    "src/vndcash/data",
    "src/vndcash/models",
    "src/vndcash/training",
    "src/vndcash/evaluation",
    "src/vndcash/inference",
    "src/vndcash/utils",
    "scripts",
    "app",
    "tests",
    "artifacts/runs",
    "artifacts/exported_models",
    "artifacts/figures",
    "artifacts/reports",
    "docs",
]

# 2. Nội dung các tệp khởi tạo (Cấu hình, Core Constants & Skeleton Docstrings)
FILES_CONTENT = {
    ".gitignore": """# Python & Virtual Environment
.venv/
venv/
__pycache__/
*.py[cod]
*.egg-info/

# Dữ liệu nặng & Kết quả huấn luyện
data/processed/
artifacts/runs/
artifacts/exported_models/
*.pt
*.onnx
*.tflite

# IDE & OS
.vscode/
.idea/
.DS_Store
Thumbs.db
""",
    "requirements.txt": """# Core Object Detection & Computer Vision
ultralytics>=8.3.0
opencv-python>=4.8.0
Pillow>=10.0.0
numpy>=1.24.0
pandas>=2.0.0
PyYAML>=6.0.1
tqdm>=4.66.0

# Visualization & Evaluation
matplotlib>=3.7.0
seaborn>=0.13.0
scikit-learn>=1.3.0

# Vietnamese Text-to-Speech (Offline Audio Generation & Playback)
edge-tts>=6.1.10
pygame>=2.5.2

# Web UI Demo
streamlit>=1.32.0
""",
    "pyproject.toml": """[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "vndcash"
version = "2.0.0"
description = "VNDCash v2 - Multi-Banknote Vietnamese Currency Detection with YOLOv11"
requires-python = ">=3.9"

[tool.setuptools.packages.find]
where = ["src"]
""",
    "README.md": """# VNDCash v2: Nhận Diện Đa Tờ Tiền Giấy Việt Nam Bằng YOLOv11

Hệ thống phát hiện và nhận diện đồng thời nhiều tờ tiền giấy Việt Nam (9 mệnh giá từ 1.000 VND đến 500.000 VND) theo thời gian thực, tích hợp ổn định khung hình ByteTrack, chế độ Máy tính tiền (Cash Counter) và giọng đọc tiếng Việt tự nhiên ngoại tuyến.

## Cấu trúc 5 Stack triển khai
- **Stack 01 (`src/vndcash/data/`)**: Gán nhãn bán tự động, kiểm định tọa độ YOLO & chia tập chống rò rỉ `note_id`.
- **Stack 02 (`src/vndcash/models/`, `training/`)**: Khởi tạo và huấn luyện đối chứng `YOLOv11n` vs `YOLOv11s`.
- **Stack 03 (`src/vndcash/evaluation/`, `tracker.py`)**: Đánh giá `mAP@50`, Confusion Matrix & ổn định nhãn ByteTrack.
- **Stack 04 (`src/vndcash/inference/`)**: Suy luận đa đối tượng, Confidence Gate (`>= 0.80`) & tính tổng tiền.
- **Stack 05 (`app/`, `tts_vietnamese.py`)**: Giao diện Camera Scanner thời gian thực, Web Streamlit & âm thanh tiếng Việt.
""",
    # --- CONFIGS ---
    "configs/vndcash_dataset.yaml": """# Cấu hình Dataset chuẩn Ultralytics YOLOv11
path: ../data/processed/yolo_dataset
train: images/train
val: images/val
test: images/test

nc: 9
names:
  0: "1000"
  1: "2000"
  2: "5000"
  3: "10000"
  4: "20000"
  5: "50000"
  6: "100000"
  7: "200000"
  8: "500000"
""",
    "configs/yolo11n.yaml": """# Cấu hình huấn luyện YOLOv11-Nano (Ưu tiên tốc độ Webcam / CPU)
model:
  weights: "yolo11n.pt"
  run_name: "yolo11n_vndcash"

training:
  data_yaml: "configs/vndcash_dataset.yaml"
  epochs: 80
  batch: 16
  imgsz: 640
  patience: 20
  optimizer: "AdamW"
  lr0: 0.001
  seed: 42
  project: "artifacts/runs"
""",
    "configs/yolo11s.yaml": """# Cấu hình huấn luyện YOLOv11-Small (Ưu tiên độ chính xác mAP)
model:
  weights: "yolo11s.pt"
  run_name: "yolo11s_vndcash"

training:
  data_yaml: "configs/vndcash_dataset.yaml"
  epochs: 80
  batch: 16
  imgsz: 640
  patience: 20
  optimizer: "AdamW"
  lr0: 0.001
  seed: 42
  project: "artifacts/runs"
""",
    "configs/inference.yaml": """# Cấu hình suy luận, ByteTrack & Giọng đọc tiếng Việt
model:
  weights_path: "artifacts/runs/yolo11n_vndcash/weights/best.pt"
  imgsz: 640
  conf_threshold: 0.80
  iou_threshold: 0.45

tracking:
  tracker_type: "bytetrack.yaml"
  window_size: 5
  min_votes: 3

tts:
  audio_dir: "assets/audio"
  cooldown_seconds: 3.0
  enable_cash_counter: true
""",
    # --- CORE PACKAGE CONSTANTS ---
    "src/vndcash/__init__.py": '''"""VNDCash v2.0 Core Package - Định nghĩa hằng số dùng chung cho toàn bộ 5 Stack."""

__version__ = "2.0.0"

# 9 mệnh giá hợp lệ theo thứ tự class_id (0 -> 8)
CLASS_NAMES = [
    "1000",
    "2000",
    "5000",
    "10000",
    "20000",
    "50000",
    "100000",
    "200000",
    "500000",
]

# Ánh xạ tên thư mục gốc từ v1 sang class_id của YOLOv11
DENOM_FOLDER_TO_ID = {
    "001000": 0,
    "002000": 1,
    "005000": 2,
    "010000": 3,
    "020000": 4,
    "050000": 5,
    "100000": 6,
    "200000": 7,
    "500000": 8,
}

# Các thư mục ngoại lai từ dataset v1 cần bỏ qua khi gán nhãn tự động
EXCLUDED_FOLDERS = {"000000", "000200", "000500", "multi_note"}

# Ánh xạ class_id sang giá trị số nguyên phục vụ chế độ Máy tính tiền (Cash Counter)
ID_TO_VALUE = {
    0: 1000,
    1: 2000,
    2: 5000,
    3: 10000,
    4: 20000,
    5: 50000,
    6: 100000,
    7: 200000,
    8: 500000,
}
''',
    # --- STACK 01: DATA & AUTO-LABELING ---
    "src/vndcash/data/__init__.py": '"""Stack 01: Data Engineering, Auto-Labeling, Validation & Grouped Split."""\n',
    "src/vndcash/data/validation.py": '''"""[STACK 01 - Nguyễn Đức Thịnh] Kiểm định chất lượng nhãn YOLO & dữ liệu.

Input:
    - image_dir (Path): Thư mục chứa ảnh.
    - label_dir (Path): Thư mục chứa tệp nhãn .txt chuẩn YOLO.
Output:
    - validate_yolo_annotations(...) -> dict: Báo cáo số lượng lỗi (thiếu file nhãn,
      class_id ngoài [0..8], tọa độ x_c, y_c, w, h vượt ngoài [0.0, 1.0]).
"""
''',
    "src/vndcash/data/split.py": '''"""[STACK 01 - Nguyễn Đức Thịnh] Chia tập Train/Val/Test chống rò rỉ dữ liệu.

Input:
    - metadata_df (pd.DataFrame): Bảng chứa image_path, label_path, note_id, is_hard_case.
    - ratios (tuple): Tỷ lệ chia (0.70, 0.15, 0.15).
Output:
    - stratified_group_split(...) -> pd.DataFrame: Thêm cột 'split' đảm bảo
      train_ids.isdisjoint(val_ids) và train_ids.isdisjoint(test_ids).
    - materialize_yolo_dataset(...) -> None: Sao chép ảnh & nhãn sang data/processed/yolo_dataset/.
"""
''',
    # --- STACK 02: MODELS & TRAINING ---
    "src/vndcash/models/__init__.py": '"""Stack 02: YOLOv11 Model Factory."""\n',
    "src/vndcash/models/detector_factory.py": '''"""[STACK 02 - Tô Quang Dũng] Khởi tạo kiến trúc YOLOv11n / YOLOv11s.

Input:
    - weights_path (str): Tên mô hình pretrained ('yolo11n.pt', 'yolo11s.pt') hoặc checkpoint.
Output:
    - create_yolo_detector(weights_path: str) -> ultralytics.YOLO: Đối tượng mô hình sẵn sàng train/eval.
"""
''',
    "src/vndcash/training/__init__.py": '"""Stack 02: YOLOv11 Training Engine."""\n',
    "src/vndcash/training/yolo_trainer.py": '''"""[STACK 02 - Tô Quang Dũng] Quản lý tiến trình huấn luyện YOLOv11.

Input:
    - config (dict): Cấu hình đọc từ configs/yolo11n.yaml hoặc configs/yolo11s.yaml.
Output:
    - train_yolo_model(config: dict) -> Path: Huấn luyện và trả về đường dẫn tệp best.pt.
"""
''',
    # --- STACK 03: EVALUATION & TRACKING ---
    "src/vndcash/evaluation/__init__.py": '"""Stack 03: Object Detection Evaluation & Error Analysis."""\n',
    "src/vndcash/evaluation/metrics.py": '''"""[STACK 03 - Nguyễn Trường Tân] Đánh giá mô hình trên tập Frozen Test.

Input:
    - weights_path (Path): Đường dẫn best.pt.
    - data_yaml (Path): Đường dẫn configs/vndcash_dataset.yaml.
Output:
    - evaluate_detector(...) -> dict: Trả về mAP@50, mAP@50-95, Precision, Recall,
      Latency (ms/ảnh) và FPS trên CPU.
"""
''',
    "src/vndcash/evaluation/error_analysis.py": '''"""[STACK 03 - Nguyễn Trường Tân] Phân tích lỗi dự đoán (False Positives & Missed Boxes).

Input:
    - weights_path (Path), test_images_dir (Path), output_dir (Path).
Output:
    - export_error_cases(...) -> None: Lưu các ảnh dự đoán sai mệnh giá hoặc bỏ sót tờ tiền.
"""
''',
    "src/vndcash/inference/__init__.py": '"""Stack 03, 04 & 05: Multi-Banknote Detection, ByteTrack, Cash Counter & TTS."""\n',
    "src/vndcash/inference/tracker.py": '''"""[STACK 03 - Nguyễn Trường Tân] Ổn định khung hình theo thời gian bằng ByteTrack.

Input:
    - detections (list[dict]): Danh sách đối tượng kèm track_id, class_id, confidence, bbox.
Output:
    - TemporalStabilizer.update(detections) -> list[dict]: Danh sách đối tượng đã được
      lọc nhiễu qua Sliding Window Voting (5 khung hình liên tiếp).
"""
''',
    # --- STACK 04 & 05: INFERENCE, POSTPROCESS & TTS ---
    "src/vndcash/inference/detector.py": '''"""[STACK 04 - Nguyễn Quốc Trị] Wrapper suy luận đa tờ tiền bằng YOLOv11.

Input:
    - frame (np.ndarray): Khung hình BGR từ OpenCV hoặc ảnh tĩnh.
Output:
    - BanknoteDetector.predict(frame, use_tracking=True) -> list[dict]:
      Mỗi phần tử gồm {'bbox': [x1, y1, x2, y2], 'class_id': int, 'class_name': str,
      'confidence': float, 'track_id': int | None}.
"""
''',
    "src/vndcash/inference/postprocess.py": '''"""[STACK 04 - Nguyễn Quốc Trị] Confidence Gate (>= 0.80) & Máy tính tiền (Cash Counter).

Input:
    - stable_detections (list[dict]): Kết quả đã qua tracker.py.
    - conf_threshold (float): Ngưỡng tin cậy (mặc định 0.80).
Output:
    - process_detections(...) -> dict:
      {
          'valid_notes': list[dict],
          'total_amount': int,
          'counts_by_denom': dict[str, int],
          'speech_text': str,
          'state_signature': tuple
      }
"""
''',
    "src/vndcash/inference/tts_vietnamese.py": '''"""[STACK 05 - Nguyễn Quốc Trị] Phát âm thanh tiếng Việt tự nhiên ngoại tuyến (0ms latency).

Input:
    - total_amount (int) hoặc class_name (str).
Output:
    - VietnameseAudioPlayer.speak_amount(amount: int) -> None: Ghép và phát các tệp .mp3
      từ assets/audio/ trong luồng nền (threading) qua pygame.mixer, có chống spam.
"""
''',
    # --- UTILS ---
    "src/vndcash/utils/__init__.py": '"""Các tiện ích dùng chung cho toàn bộ hệ thống VNDCash v2."""\n',
    "src/vndcash/utils/config.py": '''"""Đọc và kiểm tra cấu hình YAML."""
from pathlib import Path
import yaml

def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
''',
    "src/vndcash/utils/logger.py": '''"""Cấu hình Logger chuẩn cho CLI Scripts."""
import logging

def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)
''',
    "src/vndcash/utils/paths.py": '''"""Quản lý đường dẫn gốc dự án chuẩn cross-platform."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
''',
    "src/vndcash/utils/seed.py": '''"""Cố định Random Seed đảm bảo tính tái lập thực nghiệm."""
import random
import numpy as np

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
''',
    "src/vndcash/utils/visualizer.py": '''"""[STACK 04 - Nguyễn Quốc Trị] Vẽ nhiều Bounding Box, nhãn mệnh giá & bảng tổng tiền lên khung hình.

Input:
    - frame (np.ndarray), processed_result (dict).
Output:
    - draw_detections(frame, processed_result) -> np.ndarray: Khung hình đã vẽ HUD trực quan.
"""
''',
    # --- CLI SCRIPTS ---
    "scripts/inspect_dataset.py": '''"""[STACK 01 - CLI] Thống kê số lượng ảnh, số lượng Bounding Box từng mệnh giá & tỷ lệ Hard-Case."""\n''',
    "scripts/build_metadata.py": '''"""[STACK 01 - CLI] Quét data/raw/ và data/annotations/ để xuất data/metadata/metadata.csv."""\n''',
    "scripts/create_split.py": '''"""[STACK 01 - CLI] Chạy validation, chia tập theo note_id và dựng data/processed/yolo_dataset/."""\n''',
    "scripts/train.py": '''"""[STACK 02 - CLI] Chạy huấn luyện YOLOv11: python scripts/train.py --config configs/yolo11n.yaml"""\n''',
    "scripts/evaluate.py": '''"""[STACK 03 - CLI] Đánh giá mô hình trên tập Frozen Test và xuất báo cáo JSON vào artifacts/reports/."""\n''',
    "scripts/predict.py": '''"""[STACK 04 - CLI] Chạy nhận diện trên 1 ảnh tĩnh nhiều tờ tiền và lưu ảnh kết quả."""\n''',
    "scripts/export_model.py": '''"""[STACK 04 - CLI] Xuất mô hình best.pt sang định dạng ONNX vào artifacts/exported_models/."""\n''',
    # --- APPS & TESTS ---
    "app/camera_scanner.py": '''"""[STACK 05 - App] Ứng dụng Camera thời gian thực (ByteTrack + Cash Counter + Giọng đọc tiếng Việt)."""\n''',
    "app/web_app.py": '''"""[STACK 05 - App] Giao diện Web Streamlit nhận diện ảnh nhiều tờ tiền, bảng kê & tổng tiền."""\n''',
    "tests/test_data_integrity.py": '''"""[Tiêu chuẩn #6] Kiểm thử tối giản bằng assert: kiểm tra note_id disjoint & tọa độ box [0, 1]."""\n''',
    "tests/test_inference_smoke.py": '''"""[Tiêu chuẩn #6] Kiểm thử nhanh luồng suy luận đa tờ tiền, Confidence Gate & cộng tổng tiền."""\n''',
    # --- DOCS ---
    "docs/dataset_protocol.md": "# Giao thức Dữ liệu VNDCash v2\n\n- Quy tắc gán nhãn bán tự động & hiệu đính Bounding Box.\n- Quy tắc chụp bổ sung tập Hard-Case (`data/raw/multi_note/`).\n- Quy tắc quản lý `note_id` chống rò rỉ dữ liệu.\n",
    "docs/experiment_protocol.md": "# Giao thức Thực nghiệm VNDCash v2\n\n- Cố định tập Frozen Test.\n- So sánh đối chứng `YOLOv11n` và `YOLOv11s` qua `mAP@50`, `mAP@50-95` và `FPS`.\n- Cố định ngưỡng `conf=0.80`, `window_size=5` trên validation.\n",
}

EMPTY_NOTEBOOK = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["# VNDCash v2 - Notebook Phân tích\n"],
        }
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}


def init_project() -> None:
    print(f"Khởi tạo cấu trúc VNDCash v2 tại: {PROJECT_ROOT}\n")

    # 1. Tạo thư mục
    for rel_dir in DIRECTORIES:
        dir_path = PROJECT_ROOT / rel_dir
        dir_path.mkdir(parents=True, exist_ok=True)
    print(f"[OK] Đã tạo/xác minh {len(DIRECTORIES)} thư mục.")

    # 2. Tạo các tệp mã nguồn & cấu hình (không ghi đè tệp đã có)
    created_count = 0
    skipped_count = 0
    for rel_file, content in FILES_CONTENT.items():
        file_path = PROJECT_ROOT / rel_file
        if not file_path.exists():
            file_path.write_text(content, encoding="utf-8")
            created_count += 1
        else:
            skipped_count += 1

    # 3. Tạo Jupyter Notebooks rỗng hợp lệ
    notebooks = [
        "notebooks/01_bbox_exploration.ipynb",
        "notebooks/02_error_analysis.ipynb",
    ]
    for nb_rel in notebooks:
        nb_path = PROJECT_ROOT / nb_rel
        if not nb_path.exists():
            nb_path.write_text(json.dumps(EMPTY_NOTEBOOK, indent=2), encoding="utf-8")
            created_count += 1
        else:
            skipped_count += 1

    print(f"[OK] Đã tạo mới {created_count} tệp (Bỏ qua {skipped_count} tệp đã tồn tại).")
    print("\nHoàn tất khởi tạo khung dự án 5 Stack!")


if __name__ == "__main__":
    init_project()