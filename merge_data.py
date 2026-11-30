"""Script tổng hợp mã nguồn & kiểm kê tiến độ dự án VND_Object_Detection (VNDCash v2 - YOLOv11).

Tính năng chính:
1. Phân tích cú pháp (AST) để phân loại chính xác tệp ĐÃ CÓ CODE vs tệp VẪN ĐANG TRỐNG (khung skeleton).
2. Gắn nhãn phân hệ (Stack 01 -> Stack 05) giúp theo dõi tiến độ từng nhóm công việc.
3. Kiểm kê chi tiết tài nguyên âm thanh (assets/audio), dữ liệu thô & Hard-Case (data/raw/multi_note/{images,labels}),
   nhãn YOLO (data/annotations), tập dữ liệu đã chia (data/processed/yolo_dataset) và kết quả huấn luyện (artifacts).
4. Xuất báo cáo tổng quan kèm toàn bộ mã nguồn sạch ra tệp `merged_project_data_final.txt`.
"""

import ast
import csv
import json
import os
from datetime import datetime
from pathlib import Path

# 1. Cấu hình phạm vi quét chuẩn cấu trúc VNDCash v2 (YOLOv11)
TARGET_DIRS = ["configs", "src", "scripts", "app", "tests", "docs", "notebooks"]
ROOT_FILES = ["README.md", "requirements.txt", "pyproject.toml", ".gitignore", "init_project.py"]
TARGET_EXTENSIONS = {".py", ".ipynb", ".md", ".yaml", ".yml", ".json", ".txt", ".toml"}
IGNORE_DIRS = {"__pycache__", ".ipynb_checkpoints", ".venv", "venv", ".git", ".pytest_cache", ".mypy_cache"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
OUTPUT_FILE = "merged_project_data_final.txt"

VALID_DENOM_FOLDERS = [
    "001000", "002000", "005000",
    "010000", "020000", "050000",
    "100000", "200000", "500000",
]
EXCLUDED_DENOM_FOLDERS = ["000000", "000200", "000500"]


def get_stack_tag(rel_path: str) -> str:
    """Xác định phân hệ (Stack) tương ứng của từng tệp trong VNDCash v2."""
    if rel_path.startswith("src/vndcash/data/") or rel_path in {
        "scripts/auto_label.py",
        "scripts/build_metadata.py",
        "scripts/create_split.py",
        "scripts/inspect_dataset.py",
        "tests/test_data_integrity.py",
        "notebooks/01_bbox_exploration.ipynb",
        "docs/dataset_protocol.md",
    }:
        return "Stack 01 - Data"

    if (
        rel_path.startswith("src/vndcash/models/")
        or rel_path.startswith("src/vndcash/training/")
        or rel_path in {"scripts/train.py", "scripts/export_model.py"}
    ):
        return "Stack 02 - Train/Export"

    if rel_path.startswith("src/vndcash/evaluation/") or rel_path in {
        "src/vndcash/inference/tracker.py",
        "scripts/evaluate.py",
        "notebooks/02_error_analysis.ipynb",
        "docs/experiment_protocol.md",
    }:
        return "Stack 03 - Eval/Track"

    if rel_path in {
        "src/vndcash/inference/__init__.py",
        "src/vndcash/inference/detector.py",
        "src/vndcash/inference/postprocess.py",
        "src/vndcash/utils/__init__.py",
        "src/vndcash/utils/visualizer.py",
        "scripts/predict.py",
    }:
        return "Stack 04 - Inference"

    if rel_path in {
        "src/vndcash/inference/tts_vietnamese.py",
        "scripts/generate_audio_assets.py",
        "app/camera_scanner.py",
        "app/web_app.py",
        "tests/test_inference_smoke.py",
    }:
        return "Stack 05 - TTS/Apps"

    return "Core/Config"


def extract_ipynb_content(filepath: Path) -> tuple[str, bool]:
    """Trích xuất code và markdown từ Jupyter Notebook (loại bỏ output base64); trả về (nội dung, is_empty)."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        cells = data.get("cells", [])
        content_blocks = []
        for idx, cell in enumerate(cells, start=1):
            cell_type = cell.get("cell_type")
            if cell_type in ("code", "markdown"):
                source = "".join(cell.get("source", [])).strip()
                if source:
                    content_blocks.append(f"# --- Cell {idx} ({cell_type}) ---\n{source}")

        full_text = "\n\n".join(content_blocks)
        is_empty = len(cells) <= 1 and "Notebook Phân tích" in full_text
        return full_text, is_empty
    except Exception as e:
        return f"Lỗi đọc file ipynb: {e}", False


def classify_python_file(content: str) -> tuple[str, int]:
    """Phân tích AST để xác định file .py đã có logic thực thi hay chỉ là khung docstring."""
    non_empty_lines = [
        line for line in content.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not non_empty_lines:
        return "EMPTY", 0

    try:
        tree = ast.parse(content)
        executable_nodes = [
            node for node in tree.body
            if not (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            )
        ]
        if len(executable_nodes) == 0:
            return "EMPTY_SKELETON", len(non_empty_lines)
        return "IMPLEMENTED", len(non_empty_lines)
    except SyntaxError:
        return "IMPLEMENTED_SYNTAX_WARN", len(non_empty_lines)


def classify_general_file(filepath: Path, ext: str) -> tuple[str, str, int]:
    """Đọc nội dung và phân loại trạng thái tệp: IMPLEMENTED hoặc EMPTY_SKELETON."""
    if ext == ".ipynb":
        content, is_empty = extract_ipynb_content(filepath)
        line_count = len([line for line in content.splitlines() if line.strip()])
        status = "EMPTY_SKELETON" if is_empty else "IMPLEMENTED"
        return status, content, line_count

    try:
        content = filepath.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return "READ_ERROR", f"Lỗi đọc file: {e}", 0

    if ext == ".py":
        status, line_count = classify_python_file(content)
        return status, content, line_count

    # Với các tệp cấu hình & tài liệu (.yaml, .yml, .md, .txt, .toml, .json, .gitignore)
    meaningful_lines = [
        line for line in content.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    status = "EMPTY_SKELETON" if len(meaningful_lines) == 0 else "IMPLEMENTED"
    return status, content, len(meaningful_lines)


def count_files_by_ext(directory: Path, extensions: set[str], recursive: bool = True) -> int:
    """Đếm số tệp có phần mở rộng thuộc `extensions` trong thư mục."""
    if not directory.exists():
        return 0
    iterator = directory.rglob("*") if recursive else directory.glob("*")
    return sum(1 for p in iterator if p.is_file() and p.suffix.lower() in extensions)


def audit_assets_and_data(root_dir: Path) -> list[str]:
    """Kiểm kê toàn diện tài nguyên âm thanh, dữ liệu ảnh/nhãn, tập split & kết quả huấn luyện."""
    lines = []

    # 1. Kho âm thanh tiếng Việt (assets/audio)
    denom_audio = count_files_by_ext(root_dir / "assets/audio/denominations", {".mp3"}, recursive=False)
    syllable_audio = count_files_by_ext(root_dir / "assets/audio/syllables", {".mp3"}, recursive=False)
    lines.append(
        f"- Âm thanh tiếng Việt (assets/audio/): "
        f"{denom_audio}/9 file mệnh giá (.mp3), {syllable_audio}/20 file âm tiết (.mp3)."
    )

    # 2. Dữ liệu ảnh gốc & Hard-Case (data/raw)
    raw_dir = root_dir / "data/raw"
    if raw_dir.exists():
        valid_single_imgs = sum(
            count_files_by_ext(raw_dir / folder, IMAGE_EXTENSIONS, recursive=False)
            for folder in VALID_DENOM_FOLDERS
        )
        excluded_imgs = sum(
            count_files_by_ext(raw_dir / folder, IMAGE_EXTENSIONS, recursive=False)
            for folder in EXCLUDED_DENOM_FOLDERS
        )
        multi_imgs = count_files_by_ext(raw_dir / "multi_note/images", IMAGE_EXTENSIONS, recursive=True)
        multi_lbls = count_files_by_ext(raw_dir / "multi_note/labels", {".txt"}, recursive=True)
        lines.append(
            f"- Dữ liệu thô (data/raw/): {valid_single_imgs} ảnh đơn 9 lớp hợp lệ | "
            f"{excluded_imgs} ảnh 3 lớp ngoại lai (000000/000200/000500)."
        )
        lines.append(
            f"  + Tập Hard-Case (data/raw/multi_note/): {multi_imgs} ảnh (images/) & {multi_lbls} nhãn YOLO (labels/)."
        )

    # 3. Nhãn YOLO đã sinh & danh sách cần duyệt tay (data/annotations)
    ann_dir = root_dir / "data/annotations"
    if ann_dir.exists():
        yolo_txts = count_files_by_ext(ann_dir, {".txt"}, recursive=True)
        lines.append(f"- Nhãn YOLO đơn ảnh (data/annotations/): {yolo_txts} file .txt.")
        review_csv = ann_dir / "review_needed.csv"
        if review_csv.exists():
            with open(review_csv, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            lines.append(f"  + Danh sách cần hiệu đính tay (review_needed.csv): {len(rows)} ảnh.")

    # 4. Bảng hồ sơ & phân chia tập (data/metadata)
    for meta_name in ["metadata.csv", "splits.csv"]:
        meta_file = root_dir / "data/metadata" / meta_name
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                row_count = max(0, sum(1 for _ in f) - 1)
            lines.append(f"- Bảng dữ liệu data/metadata/{meta_name}: ĐÃ TẠO ({row_count} dòng).")
        else:
            lines.append(f"- Bảng dữ liệu data/metadata/{meta_name}: CHƯA TẠO.")

    # 5. Bộ dữ liệu chuẩn Ultralytics YOLOv11 (data/processed/yolo_dataset)
    yolo_ds_dir = root_dir / "data/processed/yolo_dataset"
    if yolo_ds_dir.exists():
        split_stats = []
        for split_name in ["train", "val", "test"]:
            n_img = count_files_by_ext(yolo_ds_dir / "images" / split_name, IMAGE_EXTENSIONS, recursive=False)
            n_lbl = count_files_by_ext(yolo_ds_dir / "labels" / split_name, {".txt"}, recursive=False)
            split_stats.append(f"{split_name}: {n_img} ảnh / {n_lbl} nhãn")
        lines.append(f"- Dataset đóng gói YOLOv11 (data/processed/yolo_dataset/): {', '.join(split_stats)}.")

    # 6. Kết quả huấn luyện, trực quan hóa & xuất mô hình (artifacts)
    art_dir = root_dir / "artifacts"
    if art_dir.exists():
        preview_imgs = count_files_by_ext(art_dir / "figures/auto_label_preview", IMAGE_EXTENSIONS, recursive=True)
        n_best = "CÓ" if (art_dir / "runs/yolo11n_vndcash/weights/best.pt").exists() else "CHƯA"
        s_best = "CÓ" if (art_dir / "runs/yolo11s_vndcash/weights/best.pt").exists() else "CHƯA"
        exported_onnx = count_files_by_ext(art_dir / "exported_models", {".onnx", ".tflite", ".ncnn"}, recursive=True)
        reports = count_files_by_ext(art_dir / "reports", {".json", ".csv", ".md"}, recursive=True)
        lines.append(
            f"- Thực nghiệm & Trọng số (artifacts/): YOLOv11n best.pt [{n_best}] | YOLOv11s best.pt [{s_best}] | "
            f"Exported models: {exported_onnx} | Reports: {reports} | Preview auto-label: {preview_imgs} ảnh."
        )

    return lines


def merge_files() -> None:
    root_dir = Path(__file__).resolve().parent
    implemented_files = []
    empty_files = []
    collected_records = []

    # Bước 1: Thu thập danh sách tệp cần quét
    candidate_paths: list[Path] = []
    for root_file in ROOT_FILES:
        fp = root_dir / root_file
        if fp.exists() and fp.is_file():
            candidate_paths.append(fp)

    for dir_name in TARGET_DIRS:
        dir_path = root_dir / dir_name
        if not dir_path.exists():
            continue
        for current_root, dirs, files in os.walk(dir_path):
            dirs[:] = sorted([d for d in dirs if d not in IGNORE_DIRS])
            for file in sorted(files):
                fp = Path(current_root) / file
                if fp.suffix.lower() in TARGET_EXTENSIONS:
                    candidate_paths.append(fp)

    # Bước 2: Phân tích nội dung, gắn nhãn Stack và phân loại trạng thái từng tệp
    for fp in candidate_paths:
        rel_path = fp.relative_to(root_dir).as_posix()
        ext = fp.suffix.lower()
        status, content, line_count = classify_general_file(fp, ext)
        stack_tag = get_stack_tag(rel_path)

        record = {
            "rel_path": rel_path,
            "stack": stack_tag,
            "status": status,
            "content": content,
            "line_count": line_count,
        }
        collected_records.append(record)

        if status.startswith("IMPLEMENTED"):
            implemented_files.append(record)
        else:
            empty_files.append(record)

    # Bước 3: Kiểm kê dữ liệu & tài nguyên
    data_audit_lines = audit_assets_and_data(root_dir)

    # Bước 4: Ghi báo cáo tổng hợp & nội dung chi tiết ra tệp đầu ra
    output_path = root_dir / OUTPUT_FILE
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(output_path, "w", encoding="utf-8") as out:
        out.write("=" * 80 + "\n")
        out.write("BÁO CÁO TỔNG HỢP TIẾN ĐỘ & MÃ NGUỒN DỰ ÁN: VND_Object_Detection (VNDCash v2)\n")
        out.write(f"Thời điểm xuất: {timestamp}\n")
        out.write("=" * 80 + "\n\n")

        out.write("I. TỔNG QUAN TÌNH HÌNH DỰ ÁN (PROJECT STATUS DASHBOARD)\n")
        out.write("-" * 80 + "\n")
        total_files = len(collected_records)
        pct_done = (len(implemented_files) / max(1, total_files)) * 100
        out.write(
            f"- Tổng số tệp mã nguồn/cấu hình/tài liệu đã quét : {total_files} tệp\n"
            f"- Đã khởi động (Có mã nguồn/cấu hình thực thi)     : {len(implemented_files)} tệp ({pct_done:.1f}%)\n"
            f"- Hiện tại vẫn đang trống (Khung Skeleton)        : {len(empty_files)} tệp ({100 - pct_done:.1f}%)\n\n"
        )

        out.write("1. Tình trạng Dữ liệu, Âm thanh & Kết quả huấn luyện:\n")
        for line in data_audit_lines:
            out.write(f"   {line}\n")
        out.write("\n")

        out.write("2. Danh sách các tệp ĐÃ KHỞI ĐỘNG / CÓ NỘI DUNG THỰC THI:\n")
        for rec in implemented_files:
            out.write(f"   [OK] [{rec['stack']}] {rec['rel_path']} ({rec['line_count']} dòng)\n")
        out.write("\n")

        out.write("3. Danh sách các tệp HIỆN TẠI VẪN ĐANG TRỐNG (Cần tiếp tục triển khai):\n")
        for rec in empty_files:
            out.write(f"   [TRỐNG] [{rec['stack']}] {rec['rel_path']}\n")
        out.write("\n")

        out.write("=" * 80 + "\n")
        out.write("II. CHI TIẾT NỘI DUNG CÁC TỆP ĐÃ KHỞI ĐỘNG (IMPLEMENTED FILES)\n")
        out.write("=" * 80 + "\n")
        for rec in implemented_files:
            out.write(f"\n{'=' * 65}\n")
            out.write(f"FILE: {rec['rel_path']}  |  {rec['stack']}  |  TRẠNG THÁI: {rec['status']}\n")
            out.write(f"{'=' * 65}\n\n")
            out.write(rec["content"].rstrip() + "\n")

        out.write("\n" + "=" * 80 + "\n")
        out.write("III. CHI TIẾT KHUNG GIAO TIẾP CÁC TỆP ĐANG TRỐNG (EMPTY SKELETON FILES)\n")
        out.write("=" * 80 + "\n")
        for rec in empty_files:
            out.write(f"\n{'-' * 65}\n")
            out.write(f"FILE: {rec['rel_path']}  |  {rec['stack']}  |  TRẠNG THÁI: {rec['status']}\n")
            out.write(f"{'-' * 65}\n")
            out.write(rec["content"].rstrip() + "\n")

    # In tóm tắt trực tiếp ra màn hình Console
    print("=" * 70)
    print("TỔNG KẾT TÌNH HÌNH DỰ ÁN VND_Object_Detection (VNDCash v2)")
    print("=" * 70)
    print(f"Đã khởi động (Có code/cấu hình): {len(implemented_files)}/{total_files} tệp ({pct_done:.1f}%)")
    print(f"Vẫn đang trống (Khung skeleton): {len(empty_files)}/{total_files} tệp")
    print("-" * 70)
    for line in data_audit_lines:
        print(line)
    print("=" * 70)
    print(f"Đã xuất toàn bộ báo cáo & mã nguồn vào: {OUTPUT_FILE}")


if __name__ == "__main__":
    merge_files()