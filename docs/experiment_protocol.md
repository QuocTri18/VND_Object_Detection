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

*Chưa chạy: cần `best.pt` của Stack 02 (không có trong Git). Sau khi chạy bước 2 ở mục 5, dán nội dung `artifacts/reports/evaluation/model_comparison.md` vào đây và ghi cấu hình máy đo.*

| Mô hình | mAP@50 | mAP@50-95 | Precision | Recall | Latency (ms) | FPS |
|---|---|---|---|---|---|---|
| YOLOv11n | | | | | | |
| YOLOv11s | | | | | | |

Máy đo: ...

### 6.3. Phân tích lỗi (YOLOv11n, conf 0.80)

*Điền từ `error_summary.json` và notebook: số lỗi theo loại, cặp mệnh giá hay nhầm, tỷ lệ tổng tiền đúng, nhận xét về lớp 10000.*
