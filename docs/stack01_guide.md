# HƯỚNG DẪN TRIỂN KHAI & KIỂM ĐỊNH STACK 01
## Data Engineering, Hard-Case Curation & Zero-Leakage Split Pipeline
> **Dự án**: VNDCash v2 - Hệ thống nhận diện đa mệnh giá tiền giấy Việt Nam bằng YOLOv11  
> **Người phụ trách chính**: Nguyễn Đức Thịnh (Thành viên A - Data Engineer)  
> **Người phối hợp / Đánh giá chéo**: Thành viên phụ (Data QA / Peer Reviewer)  
> **Repository**: [https://github.com/QuocTri18/VND_Object_Detection](https://github.com/QuocTri18/VND_Object_Detection)  

---

## 1. Tổng quan & Mục tiêu của Stack 01

Stack 01 đóng vai trò là **"Nền móng dữ liệu"** cho toàn bộ đề tài. Nếu dữ liệu bị nhầm nhãn, tọa độ bounding box bị sai lệch, hoặc xảy ra hiện tượng rò rỉ dữ liệu (data leakage) giữa tập train và tập test, mô hình YOLOv11 ở các Stack sau (Stack 02 - Training) sẽ bị học vẹt, độ chính xác ảo và thất bại khi nhận diện thực tế ngoài camera.

### Mục tiêu kỹ thuật cốt lõi:
1. **Thu nạp & Chuẩn hóa 9 mệnh giá tiền Việt Nam**: 1.000đ, 2.000đ, 5.000đ, 10.000đ, 20.000đ, 50.000đ, 100.000đ, 200.000đ, 500.000đ.
2. **Làm sạch & Kiểm định tọa độ Bounding Box**: Đảm bảo 100% tọa độ chuẩn hóa $[x_{center}, y_{center}, w, h] \in [0.0, 1.0]$.
3. **Phân chia tập Zero Data Leakage tuyệt đối**: Phân chia Train (70%) / Val (15%) / Test (15%) theo thuật toán nhóm (`note_id` & `hash MD5`), đảm bảo các góc chụp của cùng một tờ tiền không bao giờ xuất hiện đồng thời ở cả train lẫn test.
4. **Cung cấp API và cấu hình chuẩn YOLO**: Tạo file `dataset.yaml` và các manifest định danh sẵn sàng nạp ngay vào Ultralytics YOLOv11.

---

## 2. Nguồn dữ liệu & Trích dẫn bản quyền (Attribution)

| Bộ dữ liệu | Nguồn & Tác giả | Quy mô | Vai trò trong dự án |
| :--- | :--- | :---: | :--- |
| **Multi-note (v2)** | Tác giả **Anng** trên [Roboflow Universe](https://universe.roboflow.com/anng-ismb4/vietnamese-currency-lgi9i-sl5x1)<br>Giấy phép: **CC BY 4.0** | 1.898 ảnh raw<br>6.731 Bounding Box | Tập dữ liệu chính cho bài toán nhận diện nhiều tờ tiền cùng lúc, tiền bị che khuất (occlusion), gập nếp, chụp nghiêng. |
| **Single-note (v1)** | Tác giả **Nguyễn Trọng Đại** trên [Kaggle](https://www.kaggle.com/datasets/nguyentrongdai/vietnamese-currency) | 2.712 ảnh tĩnh 9 mệnh giá | Tập đối chứng đơn mẫu (baseline benchmark) và hỗ trợ sinh mẫu đa dạng. |

---

## 3. Cấu trúc thư mục & Tệp tin Stack 01

```text
VND_Object_Detection/
├── configs/
│   └── dataset.yaml                  # Cấu hình dataset chuẩn YOLO (9 classes & đường dẫn split)
├── data/
│   ├── raw/
│   │   └── multi_note/
│   │       ├── images/               # 1.898 ảnh chụp thực tế (.jpg)
│   │       └── labels/               # 1.898 file nhãn YOLO (.txt)
├── docs/
│   ├── dataset_protocol.md           # Đặc tả giao thức chuẩn hóa dữ liệu & phân chia
│   └── stack01_guide.md              # File hướng dẫn triển khai này
├── manifests/
│   ├── metadata.csv                  # Bảng dữ liệu quản lý toàn bộ mẫu, kích thước, MD5 hash
│   ├── splits.csv                    # Danh sách phân chia Train / Val / Test theo note_id
│   ├── train.txt                     # Danh sách đường dẫn ảnh cho tập Train (70%)
│   ├── val.txt                       # Danh sách đường dẫn ảnh cho tập Validation (15%)
│   └── test.txt                      # Danh sách đường dẫn ảnh cho tập Test (15%)
├── notebooks/
│   └── 01_bbox_exploration.ipynb     # Notebook EDA trực quan hóa nhãn & phân tích bounding box
├── reports/
│   └── dataset_audit_report.md       # Báo cáo kiểm định chất lượng dữ liệu chi tiết
├── scripts/
│   ├── build_metadata.py             # Script tự động trích xuất metadata và tính hash MD5
│   ├── create_splits.py              # Script chia train/val/test chống rò rỉ (Zero-Leakage)
│   └── inspect_dataset.py            # Script rà soát lỗi bounding box và thống kê phân bổ
├── src/
│   └── data/
│       ├── data_api.py               # Module API nạp dữ liệu thống nhất cho PyTorch/YOLO
│       ├── split_dataset.py          # Thuật toán GroupKFold split theo nhóm note_id
│       └── yolo_validator.py         # Bộ kiểm định tọa độ nhãn và phát hiện ảnh hỏng
└── tests/
    └── test_data_integrity.py        # 7 bài Unit test tự động kiểm tra toàn vẹn và chống rò rỉ
```

---

## 4. Bảng quy chuẩn Class ID (9 Mệnh giá)

Trong tất cả các file nhãn `.txt`, số đầu tiên đại diện cho `class_id` theo đúng quy ước số nguyên tăng dần:

| Class ID | Mệnh giá (VND) | Loại chất liệu | Màu sắc nhận diện chính |
| :---: | :---: | :---: | :--- |
| **0** | 1.000 | Cotton | Xanh tím nhạt |
| **1** | 2.000 | Cotton | Nâu sẫm |
| **2** | 5.000 | Cotton | Xanh lơ sẫm |
| **3** | 10.000 | Polymer | Nâu vàng |
| **4** | 20.000 | Polymer | Xanh lơ (dễ nhầm với 500k nếu góc hẹp) |
| **5** | 50.000 | Polymer | Đỏ hồng / tím nhạt |
| **6** | 100.000 | Polymer | Xanh lá cây |
| **7** | 200.000 | Polymer | Đỏ cam |
| **8** | 500.000 | Polymer | Xanh lơ / lục đậm |

*Định dạng mỗi dòng trong file nhãn `.txt`:*
```text
<class_id> <x_center> <y_center> <width> <height>
```
*(Trong đó tọa độ tâm và kích thước đều là số thực trong khoảng $(0.0, 1.0)$).*

---

## 5. Hướng dẫn thiết lập môi trường & Chạy Pipeline

### Bước 1: Kéo mã nguồn và cài đặt thư viện
```bash
git clone https://github.com/QuocTri18/VND_Object_Detection.git
cd VND_Object_Detection
git checkout main
pip install pytest pyyaml pandas opencv-python pillow matplotlib seaborn
```

### Bước 2: Kiểm định tự động chất lượng dữ liệu (Unit Tests)
Chạy lệnh test tự động toàn bộ 7 tiêu chuẩn chất lượng:
```bash
pytest tests/test_data_integrity.py -v
```
**Yêu cầu nghiệm thu**: Đạt `7 passed` (100%), không có bất kỳ cảnh báo rò rỉ dữ liệu nào.

### Bước 3: Tạo lại Metadata & Splits Manifests (Nếu cập nhật thêm ảnh)
Khi có thêm ảnh mới vào `data/raw/multi_note/`:
```bash
# 1. Quét và tạo bảng metadata
python scripts/build_metadata.py

# 2. Phân chia tập dữ liệu chống rò rỉ 70/15/15
python scripts/create_splits.py

# 3. Chạy báo cáo kiểm toán dataset
python scripts/inspect_dataset.py
```

### Bước 4: Khám phá dữ liệu trên Jupyter Notebook
Khởi chạy notebook trực quan hóa:
```bash
jupyter notebook notebooks/01_bbox_exploration.ipynb
```
Notebook cung cấp:
- Trực quan hóa hình ảnh thực tế kèm khung bounding box và tên mệnh giá tiếng Việt.
- Biểu đồ phân bố số lượng bounding box theo từng mệnh giá.
- Biểu đồ phân tích kích thước và tỷ lệ khung hình (Aspect Ratio) của các tờ tiền.

---

## 6. Hướng dẫn dành cho Bạn phụ (Data QA & Peer Reviewer)

Để phân chia công việc nhóm rõ ràng và có đóng góp điểm số công bằng, bạn phụ đảm nhận vai trò **Người thẩm định & Kiểm toán chất lượng độc lập (Data QA / Peer Reviewer)** với 3 nhiệm vụ chính:

### Nhiệm vụ 1: Chạy kiểm thử độc lập trên môi trường máy cá nhân
- Kéo nhánh `main` về máy riêng, cài môi trường và chạy `pytest tests/test_data_integrity.py -v`.
- Xác nhận các test case pass 100% trên hệ điều hành của bạn (Windows/macOS/Linux).

### Nhiệm vụ 2: Mở rộng phân tích trực quan trong `notebooks/01_bbox_exploration.ipynb`
Viết thêm 1–2 biểu đồ phân tích bổ trợ và ghi nhận xét (Insight):
1. **Biểu đồ mật độ tờ tiền trên mỗi ảnh (Object Density)**:
   - Đếm xem trong tập dữ liệu: có bao nhiêu ảnh chụp 1 tờ, 2–3 tờ, hoặc từ 4 tờ trở lên.
   - *Ý nghĩa thực tế*: Giúp nhóm chọn ngưỡng NMS (Non-Maximum Suppression) khi dự đoán nhiều tờ tiền nằm sát nhau.
2. **Biểu đồ diện tích Bounding Box (Scale Distribution)**:
   - Tính diện tích $Area = Width \times Height$ để phân loại đối tượng nhỏ (Small), vừa (Medium), lớn (Large) theo tiêu chuẩn COCO.
   - *Ý nghĩa thực tế*: Giúp nhóm quyết định độ phân giải ảnh đầu vào khi huấn luyện YOLO (`imgsz=640` hay cao hơn).

### Nhiệm vụ 3: Soát lỗi nhãn thủ công (Spot-check 50–100 ảnh)
- Sử dụng hàm vẽ ảnh trong notebook để soi ngẫu nhiên khoảng 50–100 ảnh.
- Chú ý các trường hợp đặc biệt (Edge Cases):
  - Tờ 20.000đ và 500.000đ có bị gán nhầm lẫn do cùng tông màu xanh lơ không.
  - Tờ tiền bị gập đôi hoặc bị tờ khác che khuất hơn 50% diện tích có được gán nhãn chính xác không.
- Ghi nhận xét vào mục Reviewer trong `reports/dataset_audit_report.md` và thực hiện Commit/Push lên Git nhóm.

---

## 7. Bàn giao cho Stack 02 (Training YOLOv11)

Thành viên phụ trách Stack 02 (Training) có thể sử dụng ngay cấu hình dữ liệu của Stack 01 để huấn luyện mô hình bằng lệnh Ultralytics chuẩn:

```bash
# Huấn luyện mô hình YOLOv11 Nano Baseline
yolo detect train data=configs/dataset.yaml model=yolo11n.pt epochs=100 imgsz=640 batch=16 device=0 project=runs/train name=yolo11n_baseline

# Huấn luyện mô hình YOLOv11 Small
yolo detect train data=configs/dataset.yaml model=yolo11s.pt epochs=100 imgsz=640 batch=16 device=0 project=runs/train name=yolo11s_experiment
```

---
*Tài liệu được biên soạn bởi **Nguyễn Đức Thịnh** - Thành viên A (Stack 01: Data Engineering).*
