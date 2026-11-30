# VNDCash v2: Nhận Diện Đa Tờ Tiền Giấy Việt Nam Bằng YOLOv11

Hệ thống phát hiện và nhận diện đồng thời nhiều tờ tiền giấy Việt Nam (9 mệnh giá từ 1.000 VND đến 500.000 VND) theo thời gian thực, tích hợp ổn định khung hình ByteTrack, chế độ Máy tính tiền (Cash Counter) và giọng đọc tiếng Việt tự nhiên ngoại tuyến.

## 1. Nguồn Dữ Liệu & Bản Quyền (Dataset & Attribution)
- **Bộ dữ liệu v2 (Đa tờ tiền YOLOv11)**: Tác giả **Anng** trên nền tảng **[Roboflow Universe]**: [Vietnamese Currency.v10-v4.yolov11](https://universe.roboflow.com/anng-ismb4/vietnamese-currency-lgi9i-sl5x1). Cung cấp gần 2.400 hình ảnh gốc độc lập (hơn 3.800 ảnh tăng cường) với đa dạng góc chụp của 9 mệnh giá tiền giấy Việt Nam (gập nếp, chụp nghiêng, xếp chồng, đa mệnh giá đồng thời). Giấy phép: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Bộ dữ liệu v1 (Tiền đơn lẻ tiền đề)**: Tác giả **Nguyễn Trọng Đại** trên **Kaggle**: [Vietnamese Currency](https://www.kaggle.com/datasets/nguyentrongdai/vietnamese-currency) (2.712 ảnh tĩnh 9 mệnh giá). Dùng làm baseline đối chứng và nạp vào pipeline gán nhãn bán tự động OpenCV.
- **Tập dữ liệu chuẩn hóa (Stack 01)**: Trích chọn **1.898 ảnh đa tờ tiền thực tế** ($\ge 2$ tờ/ảnh) với **6.731 Bounding Box** chuẩn hóa theo chuẩn YOLOv11.
- **Dataset gộp (model hiện dùng)**: 11.004 ảnh từ 10 dataset Roboflow Universe (CC BY 4.0) + 600 ảnh nền v1 (0đ/200đ/500đ), tạo bằng `scripts/build_merged_dataset.py`. Nguồn: [anng](https://universe.roboflow.com/anng-ismb4/vietnamese-currency-lgi9i-sl5x1), [dominic287](https://universe.roboflow.com/dominic287/vnd_detection-tiizn), [minh-nht-nguyn-tn](https://universe.roboflow.com/minh-nht-nguyn-tn/vietnam-money-recognize), [money-recognition](https://universe.roboflow.com/money-recognition/banknotes-recognition), [objectdetection-7fy5g/vbn](https://universe.roboflow.com/objectdetection-7fy5g/vbn), [detectobject-e9sii](https://universe.roboflow.com/detectobject-e9sii) (1000/2000/5000/10000/20000vnd).

## Cài đặt & chạy ngay sau khi clone
Yêu cầu: Python 3.10–3.12, [Git LFS](https://git-lfs.com) (model `best.pt` nằm trong LFS). GPU NVIDIA không bắt buộc (CPU vẫn chạy, chậm hơn).
```powershell
git lfs install                  # 1 lần trên mỗi máy, TRƯỚC khi clone
git clone https://github.com/QuocTri18/VND_Object_Detection.git
cd VND_Object_Detection
git lfs pull                     # nếu đã clone trước khi cài LFS (best.pt chỉ ~130 byte là chưa tải)

python -m venv .venv
.\.venv\Scripts\activate
# Có GPU NVIDIA: cài torch bản CUDA TRƯỚC (bỏ qua dòng này nếu chạy CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python app/camera_scanner.py     # Webcam thời gian thực ('q' thoát, 'm' tắt tiếng)
streamlit run app/web_app.py     # Web: tải ảnh lên để nhận diện
```
Model mặc định: `artifacts/runs/yolo11s_vnd_merged/weights/best.pt`, ngưỡng tin cậy 0.50 (`configs/inference.yaml`).

**Chỉ khi cần train lại / kiểm thử** (dataset 742MB không nằm trong git): tạo API key miễn phí tại app.roboflow.com → Settings → API Keys, rồi:
```powershell
$env:ROBOFLOW_API_KEY="<key của bạn>"
python scripts/build_merged_dataset.py                         # ~5 phút -> data/processed/vnd_merged
python scripts/train.py --config configs/yolo11s_merged.yaml   # ~2 giờ trên RTX 4060
python scripts/stress_test.py --weights artifacts/runs/yolo11s_vnd_merged/weights/best.pt
```
Kết quả kiểm thử ca khó (xoay, mờ, tối, che khuất, 2 tờ, ảnh nền): `artifacts/reports/stress_test_final.md` (so với model cũ: `stress_test_baseline.md`).

## 2. Cấu trúc 5 Stack triển khai
- **Stack 01 (`src/vndcash/data/`)**: Gán nhãn bán tự động, kiểm định tọa độ YOLO & chia tập chống rò rỉ `note_id`. *(Phụ trách: Nguyễn Đức Thịnh)*
- **Stack 02 (`src/vndcash/models/`, `training/`)**: Khởi tạo và huấn luyện đối chứng `YOLOv11n` vs `YOLOv11s`.
- **Stack 03 (`src/vndcash/evaluation/`, `tracker.py`)**: Đánh giá `mAP@50`, Confusion Matrix & ổn định nhãn ByteTrack.
- **Stack 04 (`src/vndcash/inference/`)**: Suy luận đa đối tượng, Confidence Gate (`>= 0.50`, chọn trên tập val) & tính tổng tiền.
- **Stack 05 (`app/`, `tts_vietnamese.py`)**: Giao diện Camera Scanner thời gian thực, Web Streamlit & âm thanh tiếng Việt.

## 3. Kiểm thử nhanh toàn vẹn dữ liệu (Stack 01)
```bash
pytest tests/test_data_integrity.py -v
```
*(Yêu cầu: 7/7 tests passed, cam kết Zero Data Leakage tuyệt đối giữa train/val/test).*
