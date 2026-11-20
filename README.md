# VNDCash v2: Nhận Diện Đa Tờ Tiền Giấy Việt Nam Bằng YOLOv11

Hệ thống phát hiện và nhận diện đồng thời nhiều tờ tiền giấy Việt Nam (9 mệnh giá từ 1.000 VND đến 500.000 VND) theo thời gian thực, tích hợp ổn định khung hình ByteTrack, chế độ Máy tính tiền (Cash Counter) và giọng đọc tiếng Việt tự nhiên ngoại tuyến.

## 1. Nguồn Dữ Liệu & Bản Quyền (Dataset & Attribution)
- **Bộ dữ liệu v2 (Đa tờ tiền YOLOv11)**: Tác giả **Anng** trên nền tảng **[Roboflow Universe]**: [Vietnamese Currency.v10-v4.yolov11](https://universe.roboflow.com/anng-ismb4/vietnamese-currency-lgi9i-sl5x1). Cung cấp gần 2.400 hình ảnh gốc độc lập (hơn 3.800 ảnh tăng cường) với đa dạng góc chụp của 9 mệnh giá tiền giấy Việt Nam (gập nếp, chụp nghiêng, xếp chồng, đa mệnh giá đồng thời). Giấy phép: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Bộ dữ liệu v1 (Tiền đơn lẻ tiền đề)**: Tác giả **Nguyễn Trọng Đại** trên **Kaggle**: [Vietnamese Currency](https://www.kaggle.com/datasets/nguyentrongdai/vietnamese-currency) (2.712 ảnh tĩnh 9 mệnh giá). Dùng làm baseline đối chứng và nạp vào pipeline gán nhãn bán tự động OpenCV.
- **Tập dữ liệu chuẩn hóa (Stack 01)**: Trích chọn **1.898 ảnh đa tờ tiền thực tế** ($\ge 2$ tờ/ảnh) với **6.731 Bounding Box** chuẩn hóa theo chuẩn YOLOv11.

## 2. Cấu trúc 5 Stack triển khai
- **Stack 01 (`src/vndcash/data/`)**: Gán nhãn bán tự động, kiểm định tọa độ YOLO & chia tập chống rò rỉ `note_id`. *(Phụ trách: Nguyễn Đức Thịnh)*
- **Stack 02 (`src/vndcash/models/`, `training/`)**: Khởi tạo và huấn luyện đối chứng `YOLOv11n` vs `YOLOv11s`.
- **Stack 03 (`src/vndcash/evaluation/`, `tracker.py`)**: Đánh giá `mAP@50`, Confusion Matrix & ổn định nhãn ByteTrack.
- **Stack 04 (`src/vndcash/inference/`)**: Suy luận đa đối tượng, Confidence Gate (`>= 0.80`) & tính tổng tiền.
- **Stack 05 (`app/`, `tts_vietnamese.py`)**: Giao diện Camera Scanner thời gian thực, Web Streamlit & âm thanh tiếng Việt.

## 3. Kiểm thử nhanh toàn vẹn dữ liệu (Stack 01)
```bash
pytest tests/test_data_integrity.py -v
```
*(Yêu cầu: 7/7 tests passed, cam kết Zero Data Leakage tuyệt đối giữa train/val/test).*
