# VNDCash v2: Nhận Diện Đa Tờ Tiền Giấy Việt Nam Bằng YOLOv11

Hệ thống phát hiện và nhận diện đồng thời nhiều tờ tiền giấy Việt Nam (9 mệnh giá từ 1.000 VND đến 500.000 VND) theo thời gian thực, tích hợp ổn định khung hình ByteTrack, chế độ Máy tính tiền (Cash Counter) và giọng đọc tiếng Việt tự nhiên ngoại tuyến.

## Cấu trúc 5 Stack triển khai
- **Stack 01 (`src/vndcash/data/`)**: Gán nhãn bán tự động, kiểm định tọa độ YOLO & chia tập chống rò rỉ `note_id`.
- **Stack 02 (`src/vndcash/models/`, `training/`)**: Khởi tạo và huấn luyện đối chứng `YOLOv11n` vs `YOLOv11s`.
- **Stack 03 (`src/vndcash/evaluation/`, `tracker.py`)**: Đánh giá `mAP@50`, Confusion Matrix & ổn định nhãn ByteTrack.
- **Stack 04 (`src/vndcash/inference/`)**: Suy luận đa đối tượng, Confidence Gate (`>= 0.80`) & tính tổng tiền.
- **Stack 05 (`app/`, `tts_vietnamese.py`)**: Giao diện Camera Scanner thời gian thực, Web Streamlit & âm thanh tiếng Việt.
