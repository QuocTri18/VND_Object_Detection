# Giao thức Thực nghiệm VNDCash v2 (Stack 03)

> **Người phụ trách**: Lê Quang Minh Nhật (Stack 03: Evaluation & Error Analysis & ByteTrack Stabilization)
> **Mã hạng mục**: Stack307
> **Mã nguồn liên quan**: `src/vndcash/evaluation/`, `src/vndcash/inference/tracker.py`, `scripts/evaluate.py`, `notebooks/02_error_analysis.ipynb`, `tests/test_evaluation.py`

Tài liệu này quy định cách đánh giá mô hình để mọi số liệu trong báo cáo đều tái lập được và so sánh được với nhau.

---

## 1. Nguyên tắc chung

- **Cố định tập Frozen Test.** Tập `test` (296 ảnh, 1.076 hộp) do Stack 01 chia theo cụm `note_id`, đảm bảo không trùng `note_id` hay MD5 với train/val (`tests/test_data_integrity.py`). Tập này **không** được dùng để huấn luyện, chọn checkpoint hay chỉnh tham số. Mọi quyết định (chọn mô hình, ngưỡng conf, tham số tracker) đưa ra trên tập `val`; tập `test` chỉ chạy một lần cho kết quả chính thức.
- **Mô hình đối chứng.** `YOLOv11n` và `YOLOv11s` huấn luyện cùng cấu hình (`configs/yolo11{n,s}.yaml`: 80 epoch, imgsz 640, AdamW, seed 42), `best.pt` chọn theo mAP trên val (Stack 02).
- **Một nguồn số liệu.** Số trong báo cáo lấy từ các tệp do `scripts/evaluate.py` sinh ra, không chép tay từ log.

## 2. Chỉ số và cách đo

| Chỉ số | Định nghĩa | Cách đo |
|---|---|---|
| mAP@50 | AP trung bình 9 lớp ở IoU 0.5 | `model.val(split="test", conf=0.001, iou=0.7)` của Ultralytics |
| mAP@50-95 | AP trung bình ở IoU 0.50 đến 0.95, bước 0.05 | như trên |
| Precision, Recall | Trung bình theo lớp tại điểm F1 tốt nhất của Ultralytics | như trên |
| mAP theo mệnh giá | P, R, mAP@50, mAP@50-95 từng lớp | `metrics.json` → `per_class` |
| Latency (ms/ảnh) | Thời gian end-to-end một khung hình: tiền xử lý + suy luận + NMS | `model.predict` batch 1 trên **CPU**, ảnh đã nạp sẵn vào RAM (giống khung hình camera), 5 lần warm-up, đo 50 ảnh đầu tập test; báo mean, median, p95 |
| FPS | 1000 / latency trung bình | như trên |
| Tổng tiền đúng | Tỷ lệ ảnh có tổng mệnh giá dự đoán đúng bằng tổng thật | `error_summary.json` → `total_amount_accuracy`, ở conf 0.80 |

Ghi chú:
- **mAP đo ở conf = 0.001** (chuẩn COCO, để có đủ đường cong Precision-Recall). **Phân tích lỗi và tổng tiền đo ở conf = 0.80**, đúng ngưỡng ứng dụng thật dùng (`configs/inference.yaml`).
- **Không dùng `metrics.speed` của `val` làm FPS chính thức.** Số đó đo ở batch 16 và chưa gồm toàn bộ pipeline. Số 112 ms và 252 ms trong bàn giao Stack 02 thuộc loại này, chỉ dùng để tham khảo.
- **Ghi lại cấu hình máy** (CPU, RAM, hệ điều hành) cạnh kết quả, vì FPS phụ thuộc phần cứng. Chỉ so sánh n và s khi đo trên cùng một máy và máy không chạy tác vụ khác.

## 3. Phân tích lỗi (conf = 0.80, IoU khớp = 0.5)

Mỗi dự đoán, xét theo confidence giảm dần, được ghép với hộp nhãn chưa ghép có IoU lớn nhất:

| Loại | Điều kiện | Ảnh hưởng tới người dùng |
|---|---|---|
| `tp` | IoU ≥ 0.5, đúng mệnh giá | - |
| `wrong_class` | IoU ≥ 0.5, sai mệnh giá | Cộng sai tiền, nghiêm trọng nhất |
| `false_positive` | Không ghép được hộp nhãn nào | Báo thừa tờ tiền |
| `missed` | Hộp nhãn không được dự đoán nào ghép | Bỏ sót tờ tiền |

Nhãn polygon (dạng segmentation của Roboflow, khoảng 55% số dòng nhãn) được quy về hộp bao ngoài, giống cách Ultralytics xử lý khi huấn luyện. Ma trận nhầm lẫn có thêm lớp `background`: hàng = nhãn thật, cột = dự đoán.

Theo bàn giao Stack 02, **mệnh giá 10000 có mAP@50-95 thấp nhất trên val (khoảng 0.866)**. Notebook dành riêng mục 6 để soi lớp này.

## 4. Ổn định nhãn theo thời gian (ByteTrack + Sliding Window Voting)

- **Theo dõi tờ tiền.** ByteTrack (`model.track(..., tracker="bytetrack.yaml")`, Stack 04) gán `track_id` cho từng tờ tiền.
- **Bỏ phiếu.** `TemporalStabilizer` lưu `(khung hình, mệnh giá, confidence)` của mỗi `track_id` trong `window_size = 5` khung hình gần nhất. Một tờ chỉ được xuất khi mệnh giá thắng có **≥ `min_votes` = 3 phiếu**.
- **Thông tin xuất ra.** Nhãn xuất ra là mệnh giá thắng phiếu; confidence là trung bình các phiếu của mệnh giá đó.
- **Hòa phiếu.** Chọn mệnh giá có tổng confidence lớn hơn; nếu vẫn hòa thì chọn mệnh giá xuất hiện gần nhất.
- **Tờ tiền biến mất.** Một track không xuất hiện thêm trong 5 khung hình sẽ bị xóa khỏi bộ nhớ.
- **Không có `track_id`.** Detection chạy không tracking được trả về nguyên trạng (`votes = 1`).
- **Cách gọi.** Phải gọi `update()` mỗi khung hình, kể cả khung hình rỗng (`[]`), để cửa sổ trượt đúng nhịp.
- **Độ trễ hiển thị.** Với 5/3, một tờ tiền mới cần ít nhất 3 khung hình trước khi được hiển thị. Ở khoảng 9 FPS trên CPU, độ trễ này vào khoảng 0.3 giây, đổi lại nhãn không nhấp nháy.
- **Tham số.** `window_size` và `min_votes` đọc từ `configs/inference.yaml` (`TemporalStabilizer.from_config`). Nếu cần chỉnh thì chỉnh trên video hoặc camera, không dùng tập test.

## 5. Quy trình chạy

```bash
# 0. Môi trường và dữ liệu
pip install -r requirements.txt pytest
python scripts/create_split.py   # tạo data/processed/yolo_dataset/ (Stack 01) nếu chưa có
# Đặt best.pt của Stack 02 vào artifacts/runs/yolo11{n,s}_vndcash/weights/best.pt

# 1. Kiểm thử Stack 03 (không cần best.pt hay dataset thật)
python -m pytest tests/test_evaluation.py -v

# 2. Đánh giá chính thức hai mô hình trên CPU, kèm phân tích lỗi ở conf 0.80
python scripts/evaluate.py \
    --weights artifacts/runs/yolo11n_vndcash/weights/best.pt artifacts/runs/yolo11s_vndcash/weights/best.pt \
    --error-analysis

# 3. Tinh chỉnh trên val (không dùng test cho việc này)
python scripts/evaluate.py --split val --output artifacts/reports/evaluation_val --error-analysis

# 4. Mở notebooks/02_error_analysis.ipynb, chạy toàn bộ và điền mục Nhận xét
```

Kết quả nằm trong `artifacts/reports/evaluation/`:

| Tệp | Nội dung |
|---|---|
| `<run>/metrics.json` | mAP, P, R, chỉ số từng lớp, latency, FPS, cấu hình đo |
| `<run>/ultralytics_val/` | PR curve, F1 curve, confusion matrix do Ultralytics vẽ |
| `<run>/errors/error_cases.csv` | Từng hộp lỗi: ảnh, loại lỗi, mệnh giá thật và dự đoán, confidence, IoU |
| `<run>/errors/per_image.csv` | Từng ảnh: số lỗi theo loại, tổng tiền thật và dự đoán, đường dẫn ảnh lỗi |
| `<run>/errors/confusion_matrix.{csv,png}`, `error_summary.json` | Ma trận nhầm lẫn và tóm tắt |
| `<run>/errors/images/` | Ảnh lỗi đã vẽ hộp: xanh lá = nhãn thật, xanh dương = dự đoán đúng, đỏ = lỗi |
| `model_comparison.{csv,md}` | Bảng so sánh các mô hình, dán vào mục 6 |

## 6. Kết quả

### 6.1. Tham khảo từ Stack 02 (tập val, không phải kết quả chính thức)

Nguồn: `docs/stack02_guide.docx`, huấn luyện trên Colab T4.

| Mô hình | mAP@50 | mAP@50-95 | Precision | Recall | Suy luận CPU (val, batch 16) |
|---|---|---|---|---|---|
| YOLOv11n | 0.991 | 0.932 | 0.986 | 0.990 | 112 ms (i5-10400H) |
| YOLOv11s | 0.990 | 0.932 | 0.989 | 0.989 | 252 ms (i5-10400H) |

### 6.2. Kết quả chính thức trên tập Frozen Test

Chạy ngày 29/11/2026 bằng `scripts/evaluate.py`, đánh giá **hai mô hình trong cùng một phiên** để so sánh tốc độ công bằng. Checkpoint do Stack 02 huấn luyện trên Colab T4 ngày 28/11.

| Mô hình | Số tham số | mAP@50 | mAP@50-95 | Precision | Recall | Latency TB (ms) | Latency p95 (ms) | FPS |
|---|---|---|---|---|---|---|---|---|
| **YOLOv11n** | 2.61 M | 0.9853 | 0.9156 | 0.9837 | 0.9876 | **57.0** | **60.4** | **17.6** |
| YOLOv11s | 9.43 M | 0.9853 | 0.9246 | 0.9886 | 0.9819 | 111.9 | 123.2 | 8.9 |

Máy đo: Apple M1, 16 GB RAM, macOS 27.0.1, CPU (không dùng GPU/MPS), Ultralytics 8.4.220, PyTorch 2.15.0. Latency đo trên 50 ảnh tập test, batch 1, warm-up 5. Một lần chạy riêng YOLOv11s trước đó cho 104.2 ms, nên dao động giữa các phiên vào khoảng ±7%.

mAP@50-95 theo mệnh giá (test):

| Mô hình | 1000 | 2000 | 5000 | 10000 | 20000 | 50000 | 100000 | 200000 | 500000 |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv11n | 0.963 | 0.950 | 0.957 | **0.850** | 0.909 | 0.928 | **0.864** | 0.891 | 0.930 |
| YOLOv11s | 0.969 | 0.953 | 0.970 | **0.864** | 0.908 | 0.935 | **0.867** | 0.912 | 0.945 |

**Kết luận so sánh n và s:**
- Hai mô hình **bằng nhau ở mAP@50 (0.985)**. YOLOv11s chỉ hơn 0.009 mAP@50-95, tức hộp bao khít hơn một chút, nhưng **chậm gấp đôi** trên CPU.
- Ở ngưỡng vận hành, tỷ lệ ảnh có tổng tiền đúng gần như nhau: n đạt 89.5%, s đạt 88.8% (mục 6.3).
- Vì vậy **giữ YOLOv11n làm mô hình mặc định cho ứng dụng**. Chọn lựa này khớp với `configs/inference.yaml` và đề xuất của Stack 02. Với 17.6 FPS trên CPU, n vẫn chạy mượt khi có tracker 5 khung hình.
- Kết quả trên test chỉ thấp hơn val (Stack 02: mAP@50 khoảng 0.99) khoảng 0.005, nên **không có dấu hiệu chỉ tốt trên val**.

### 6.3. Phân tích lỗi (conf 0.80, tập test)

296 ảnh, 1.076 tờ tiền.

| Mô hình | Đúng | Sai mệnh giá | Báo thừa | Bỏ sót | Precision | Recall | Ảnh đúng tổng tiền |
|---|---|---|---|---|---|---|---|
| YOLOv11n | 1.040 | 5 | 0 | 31 | 0.9952 | 0.9665 | **265/296 (89.5%)** |
| YOLOv11s | 1.042 | 5 | 0 | 29 | 0.9952 | 0.9684 | 263/296 (88.8%) |

Nhận xét (đã xem từng ảnh lỗi trong `errors/images/`):

1. **Cả 5 lỗi "sai mệnh giá" của cả hai mô hình đều là nhãn sai trong dữ liệu; mô hình đoán đúng.**
   - `1141_jpg.rf.*` (2 bản tăng cường) và `1143_jpg.rf.29620fd3…`: tờ tiền in rõ "500000", nhãn ghi 100000. Mô hình đoán 500000 với confidence khoảng 0.95.
   - `IMG_7167_JPG.rf.*` (2 bản): tờ dưới cùng là tờ 200000 màu đỏ, nhãn ghi 100000. Mô hình đoán 200000 với confidence khoảng 0.91 đến 0.94.

   Lỗi nhãn này kéo mAP của lớp 100000 xuống. Cần báo Stack 01 sửa nhãn (tab "FixStack" trên checklist). Stack 03 không tự sửa dữ liệu. Nếu trừ các ca này, **cả hai mô hình không nhầm mệnh giá nào ở conf 0.80**.
2. **Bỏ sót phần lớn do ngưỡng 0.80, không phải do mô hình không thấy.** Với YOLOv11s, chạy lại các ảnh bỏ sót ở conf 0.05 thì có **21/29 hộp được phát hiện đúng mệnh giá với confidence 0.54 đến 0.80**. Chỉ 6 hộp thật sự không được phát hiện.
3. **Lớp 10000 yếu nhất ở cả hai mô hình** (n bỏ sót 14, s bỏ sót 15 trên 117 tờ). Ảnh lỗi cho thấy đây là các tờ bị **cắt ở mép khung hình** (chỉ lộ một dải nhỏ), đến từ cùng một loạt ảnh chụp (`5211xxx`, `5212xxx`). Vì vậy lớp 10000 có mAP@50-95 thấp nhất, khớp với nhận xét trên val của Stack 02.
4. **Theo số tờ trong ảnh** (YOLOv11s): ảnh 3 tờ có 2.7% ảnh lỗi, ảnh 5 tờ có 11.8%, còn ảnh 4 tờ lên tới 48.6%. Nhóm 4 tờ cao bất thường vì loạt ảnh `5211xxx`/`5212xxx` (có tờ bị cắt mép) rơi gần hết vào nhóm này. Đây là đặc điểm của loạt ảnh đó, không phải do số tờ.
5. **Số lỗi bị nhân đôi.** Mỗi ảnh gốc thường có 2 bản tăng cường Roboflow cùng nằm trong tập test (cùng `note_id`, nên không bị rò rỉ dữ liệu). Vì vậy số ca lỗi độc lập chỉ khoảng một nửa số đếm ở trên.

### 6.4. Ngưỡng confidence vận hành (tập val)

Theo nguyên tắc ở mục 1, ngưỡng được xét trên **val** (`artifacts/reports/evaluation_val/<run>/conf_*`), không xét trên test. Chỉ số quyết định là **tỷ lệ ảnh có tổng tiền đúng**, vì chỉ số này đã phạt cả bỏ sót lẫn báo thừa, đúng mục tiêu của chế độ Máy tính tiền.

**YOLOv11n** (mô hình của ứng dụng):

| conf | Đúng | Sai mệnh giá | Báo thừa | Bỏ sót | Precision | Recall | Tổng tiền đúng |
|---|---|---|---|---|---|---|---|
| 0.5 | 1.034 | 4 | 7 | 6 | 0.9895 | 0.9904 | **94.2%** |
| 0.6 | 1.027 | 4 | 5 | 13 | 0.9913 | 0.9837 | 92.5% |
| 0.7 | 1.019 | 4 | 2 | 21 | 0.9941 | 0.9761 | 91.2% |
| 0.8 (hiện tại) | 1.015 | 4 | 2 | 25 | 0.9941 | 0.9722 | 90.2% |

YOLOv11s (tham khảo): ở conf 0.5 / 0.6 / 0.7 / 0.8, tỷ lệ tổng tiền đúng lần lượt là 93.6% / 93.2% / 91.5% / 89.2%; báo thừa lần lượt là 10 / 6 / 5 / 2.

**Đề xuất cho Stack 04:**
- Hạ ngưỡng `conf_threshold` trong `configs/inference.yaml` từ 0.80 xuống **0.50**. Trên val, tỷ lệ ảnh có tổng tiền đúng tăng từ 90.2% lên 94.2%, báo thừa tăng từ 2 lên 7 hộp (trên khoảng 1.050 dự đoán).
- Khi chạy trên camera, báo thừa lẻ tẻ còn bị `TemporalStabilizer` lọc thêm, vì cần ≥ 3/5 khung hình mới hiện.
- Nếu muốn thận trọng hơn thì dùng **0.60** (92.5%, 5 báo thừa).
- Quyết định cuối thuộc Stack 04. Nếu đổi ngưỡng thì chạy lại phân tích lỗi trên test với đúng ngưỡng đó, một lần, để báo cáo: `python scripts/evaluate.py --error-analysis --conf 0.5`.
