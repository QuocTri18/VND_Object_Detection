# GIAO THỨC DỮ LIỆU & PIPELINE YOLOv11 (DATASET PROTOCOL)
**Dự án**: XÂY DỰNG HỆ THỐNG NHẬN DIỆN ĐA MỆNH GIÁ TIỀN GIẤY VIỆT NAM BẰNG YOLOv11 (VNDCash v2)  
**Mã công việc**: Stack 01 - Data Engineering, Hard-Case Curation & Anti-Leakage Split (`Stack101` - `Stack114`)  
**Thành viên phụ trách (Nhóm A)**: Nguyễn Đức Thịnh (MSSV: 22696331)  
**Ngày cập nhật**: 17/11/2026  
**Trạng thái**: Hoàn thiện 100% (Nghiệm thu kiểm thử tự động `pytest tests/test_data_integrity.py` đạt 7/7 passed)

---

## 1. Bối cảnh chuyển đổi & Nguồn dữ liệu

### 1.1. Nâng cấp từ Phân loại đơn mẫu (CNN) sang Nhận diện đa vật thể (YOLOv11)
- Ban đầu bài toán phân loại đơn mẫu (Classification) chỉ nhận diện 1 tờ tiền trên nền tĩnh, không đáp ứng được thực tế khi người dùng quét một xấp tiền gồm nhiều mệnh giá cùng lúc.
- Do đó, dự án nâng cấp toàn diện sang mô hình **YOLOv11 Object Detection**, cho phép định vị (Bounding Box) và phân loại đồng thời nhiều tờ tiền thuộc các mệnh giá khác nhau trong một khung hình duy nhất.

### 1.2. Nguồn gốc dữ liệu & Trích dẫn bản quyền (Data Source & Attribution)

Dự án VNDCash v2 kế thừa và tích hợp 02 nguồn dữ liệu công khai minh bạch:

#### A. Nguồn dữ liệu v2 - Đa tờ tiền thực tế (YOLOv11 Multi-Note Dataset):
- **Tác giả & Nền tảng**: Tác giả **Anng** trên nền tảng **[Roboflow Universe]**.
- **Định danh bộ dữ liệu**: [Vietnamese Currency.v10-v4.yolov11](https://universe.roboflow.com/anng-ismb4/vietnamese-currency-lgi9i-sl5x1).
- **Quy mô tập nguồn**: Cung cấp gần 2.400 hình ảnh gốc độc lập (hơn 3.800 hình ảnh sau khi tăng cường xoay góc 90°) với nhiều góc chụp thực tế đa dạng của các mệnh giá tiền giấy Việt Nam (chụp nghiêng, xoay góc, xếp chồng, che khuất một phần, gấp nếp, nhiều mệnh giá trong một khung cảnh).
- **Giấy phép bản quyền (License)**: Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **Trích lọc cho Stack 01**:
  - Chọn lọc **1.898 ảnh đa mệnh giá thực tế** ($\ge 2$ tờ tiền/ảnh) lưu trữ tại `data/raw/multi_note/images/` và `data/raw/multi_note/labels/`.
  - Chuẩn hóa **6.731 Bounding Box** theo định dạng YOLOv11 và chuẩn hóa tọa độ $[0.0, 1.0]$.
  - Đầy đủ 9 mệnh giá theo thứ tự số nguyên: `['1000', '2000', '5000', '10000', '20000', '50000', '100000', '200000', '500000']`.

#### B. Nguồn dữ liệu v1 - Tiền đơn lẻ tiền đề (Single-Note Classification Benchmark):
- **Tác giả & Nền tảng**: Tác giả **Nguyễn Trọng Đại** trên nền tảng **Kaggle**.
- **Định danh bộ dữ liệu**: [Vietnamese Currency (Kaggle)](https://www.kaggle.com/datasets/nguyentrongdai/vietnamese-currency) (Truy xuất qua `kagglehub: nguyentrongdai/vietnamese-currency`).
- **Quy mô**: 2.712 ảnh tĩnh kích thước $192 \times 144$ pixels chia theo 12 thư mục (trong đó có 1.962 ảnh thuộc 9 mệnh giá chuẩn từ `001000` đến `500000`).
- **Vai trò trong hệ thống**: Được giữ nguyên trong `data/raw/001000...500000` làm tập đối chứng đơn mẫu và làm dữ liệu nguồn đầu vào cho script gán nhãn bán tự động `scripts/auto_label.py`.

---

## 2. Quy chuẩn Bounding Box & Định dạng Nhãn YOLOv11

### 2.1. Cấu trúc nhãn YOLOv11
Mỗi file nhãn `.txt` tương ứng với 1 file ảnh có cùng tên, mỗi dòng đại diện cho một tờ tiền:
```
<class_id> <x_center> <y_center> <width> <height>
```
Trong đó:
- `class_id`: Số nguyên từ `0` đến `8`, tương ứng với danh sách lớp theo chuẩn nhóm:
  - `0`: 1.000 VND (Cotton)
  - `1`: 2.000 VND (Cotton)
  - `2`: 5.000 VND (Cotton)
  - `3`: 10.000 VND (Polymer)
  - `4`: 20.000 VND (Polymer)
  - `5`: 50.000 VND (Polymer)
  - `6`: 100.000 VND (Polymer)
  - `7`: 200.000 VND (Polymer)
  - `8`: 500.000 VND (Polymer)
- `x_center`, `y_center`: Tọa độ tâm hộp bao chuẩn hóa $\in [0.0, 1.0]$.
- `width`, `height`: Chiều rộng và chiều cao hộp bao chuẩn hóa $\in (0.0, 1.0]$.

### 2.2. Kiểm định và Làm sạch nhãn (`data/annotations/review_needed.csv`)
Tất cả 6.731 Bounding Box được rà soát tự động thông qua `src/vndcash/data/validation.py`:
- Bù đắp và thay thế toàn bộ 1.843 ca fallback độ tương phản thấp từ single note bằng bộ dữ liệu thực tế đa tờ tiền.
- Sửa triệt để các nhãn bất thường (loại bỏ artifact kích thước $w = 0.0$).
- **Kết quả nghiệm thu**: 100% tọa độ Bounding Box nằm chính xác trong khoảng $[0.0, 1.0]$, tỷ lệ vi phạm biên hoặc suy biến là **0%**.

---

## 3. Tiêu chí Hard-Case Curation

Hệ thống thiết lập cờ `is_hard_case` trong metadata để phân loại và đảm bảo mô hình được huấn luyện trên các tình huống phức tạp thực tế:
1. **Mật độ đa tờ tiền (Multi-Note Density)**: Ảnh chứa từ 2 đến 9 tờ tiền xếp chồng, đan xen. Có tới **1.897 / 1.898 ảnh (99.9%)** là ca nhận diện đa tờ tiền.
2. **Đa mệnh giá đồng thời (Multi-Denomination)**: **1.886 / 1.898 ảnh (99.4%)** chứa từ 2 mệnh giá tiền khác nhau trở lên trong cùng một bối cảnh.
3. **Che khuất & Góc chụp nghiêng**: Bounding Box bao phủ các tờ tiền bị che khuất một phần (occlusion), bị gập nếp hoặc xoay góc trong phạm vi $0^\circ - 360^\circ$.
4. **Hộp bao kích thước nhỏ**: Bounding Box có chiều rộng hoặc chiều cao $< 0.15$ (tờ tiền chụp ở khoảng cách xa hoặc bị lấp dưới tờ tiền khác).

---

## 4. Giao thức Chia tập Chống rò rỉ dữ liệu (Anti-Leakage Group Split)

### 4.1. Nguy cơ Rò rỉ Dữ liệu trên Ảnh Tăng cường (Augmented Scenes)
Trong bộ dữ liệu Roboflow, các ảnh thường được sinh ra từ các cảnh gốc thông qua biến đổi (flip, rotate, color jitter). Nếu chia ngẫu nhiên (random split), các biến thể của cùng một cảnh vật lý sẽ lọt vào cả Train và Test, gây ra hiện tượng **Data Leakage** nghiêm trọng.

### 4.2. Giải pháp: Gom cụm theo `note_id` (Physical Base Scene)
- Trích xuất định danh cảnh gốc `note_id` từ tiền tố tên file (trước đoạn mã hash `.rf.`).
- Tổng cộng toàn bộ 1.898 ảnh được quy về **1.158 nhóm `note_id` vật lý độc lập**.
- Thuật toán `stratified_group_split_yolo` thực hiện chia phân tầng theo tỷ lệ chuẩn **70% Train / 15% Val / 15% Test** sao cho tất cả ảnh cùng `note_id` phải nằm trọn vẹn trong **DUY NHẤT một tập**.

### 4.3. Bảng phân chia thực tế (`data/metadata/splits.csv`)
| Phân vùng | Số lượng ảnh | Tỷ lệ ảnh | Số nhóm `note_id` | Tỷ lệ `note_id` | Tổng Bounding Box | Hard-Case |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 1.307 | 68.9% | 810 | 69.9% | 4.611 | 1.306 |
| **Validation** | 295 | 15.5% | 176 | 15.2% | 1.044 | 295 |
| **Test** | 296 | 15.6% | 172 | 14.9% | 1.076 | 296 |
| **Tổng cộng** | **1.898** | **100.0%** | **1.158** | **100.0%** | **6.731** | **1.897** |

> **Cam kết Zero Data Leakage**:
> - Số lượng `note_id` giao thoa giữa Train - Val: **0**
> - Số lượng `note_id` giao thoa giữa Train - Test: **0**
> - Số lượng `note_id` giao thoa giữa Val - Test: **0**
> - Số lượng mã băm MD5 giao thoa giữa các tập: **0**

---

## 5. Thống kê Phân bố Bounding Box theo Mệnh giá

Kết quả kiểm toán chi tiết từ `scripts/inspect_dataset.py` (lưu tại `artifacts/reports/yolo_audit_report.json`):

| Mệnh giá | Số BBox (Train) | Số BBox (Val) | Số BBox (Test) | Tổng BBox | Tỷ lệ toàn tập | Đánh giá |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1.000 VND** | 489 | 107 | 118 | 714 | 10.6% | Cân bằng lý tưởng |
| **2.000 VND** | 485 | 110 | 120 | 715 | 10.6% | Cân bằng lý tưởng |
| **5.000 VND** | 480 | 110 | 118 | 708 | 10.5% | Đã bù đắp đủ dữ liệu |
| **10.000 VND** | 469 | 109 | 117 | 695 | 10.3% | Cân bằng lý tưởng |
| **20.000 VND** | 500 | 115 | 111 | 726 | 10.8% | Đã bù đắp đủ dữ liệu |
| **50.000 VND** | 606 | 134 | 141 | 881 | 13.1% | Đã bù đắp đủ dữ liệu |
| **100.000 VND** | 609 | 139 | 150 | 898 | 13.3% | Đủ mẫu chuẩn |
| **200.000 VND** | 493 | 115 | 108 | 716 | 10.6% | Cân bằng lý tưởng |
| **500.000 VND** | 480 | 105 | 93 | 678 | 10.1% | Cân bằng lý tưởng |
| **Tổng cộng** | **4.611** | **1.044** | **1.076** | **6.731** | **100.0%** | **Không còn mất cân bằng lớp** |

---

## 6. Cấu trúc Bộ dữ liệu Chuẩn Ultralytics YOLOv11

Thư mục `data/processed/yolo_dataset/` được tổ chức đúng cấu trúc chuẩn của Ultralytics, sẵn sàng đưa vào lệnh `yolo train`:
```
data/processed/yolo_dataset/
├── data.yaml
├── images/
│   ├── train/  (1.307 ảnh)
│   ├── val/    (295 ảnh)
│   └── test/   (296 ảnh)
└── labels/
    ├── train/  (1.307 file .txt)
    ├── val/    (295 file .txt)
    └── test/   (296 file .txt)
```

---

## 7. Hướng dẫn Lệnh kiểm thử & Tái lập (Reproducibility)

1. **Sinh lại metadata**:
   ```bash
   python scripts/build_metadata.py
   ```
2. **Chia tập dữ liệu và xuất cây thư mục Ultralytics**:
   ```bash
   python scripts/create_split.py
   ```
3. **Kiểm toán và xuất báo cáo JSON**:
   ```bash
   python scripts/inspect_dataset.py
   ```
4. **Chạy toàn bộ unit tests kiểm định Zero Leakage**:
   ```bash
   pytest tests/test_data_integrity.py -v
   ```
