"""Script tổng hợp mã nguồn & kiểm kê tiến độ dự án VND_Object_Detection (VNDCash v2 - YOLOv11).

Tính năng chính:
1. Tự động phân tích cú pháp (AST) để phân loại chính xác tệp ĐÃ CÓ CODE vs tệp VẪN ĐANG TRỐNG (chỉ có docstring).
2. Kiểm kê nhanh tài nguyên âm thanh (assets/audio), ảnh gốc (data/raw), nhãn YOLO (data/annotations) & metadata.
3. Xuất báo cáo tổng quan tình hình kèm toàn bộ mã nguồn sạch ra tệp `merged_project_data_final.txt`.
"""

import ast
import csv
import json
import os
from datetime import datetime
from pathlib import Path

# 1. Cấu hình phạm vi quét chuẩn VNDCash v2 (YOLOv11)
TARGET_DIRS = ["configs", "src", "scripts", "app", "tests", "docs", "notebooks"]
ROOT_FILES = ["README.md", "requirements.txt", "pyproject.toml", ".gitignore", "init_project.py"]
TARGET_EXTENSIONS = {".py", ".ipynb", ".md", ".yaml", ".yml", ".json", ".txt"}
IGNORE_DIRS = {"__pycache__", ".ipynb_checkpoints", ".venv", "venv", ".git"}
OUTPUT_FILE = "merged_project_data_final.txt"


def extract_ipynb_content(filepath: Path) -> tuple[str, bool]:
    """Trích xuất code và markdown từ Jupyter Notebook; trả về (nội dung, is_empty)."""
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
        # Kiểm tra nếu notebook chỉ chứa duy nhất 1 cell tiêu đề mặc định lúc init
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
        # Loại bỏ các node chỉ là chuỗi docstring độc lập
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
        line_count = len([l for l in content.splitlines() if l.strip()])
        status = "EMPTY_SKELETON" if is_empty else "IMPLEMENTED"
        return status, content, line_count

    try:
        content = filepath.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return "READ_ERROR", f"Lỗi đọc file: {e}", 0

    if ext == ".py":
        status, line_count = classify_python_file(content)
        return status, content, line_count

    # Với các tệp .yaml, .md, .txt, .toml, .json
    meaningful_lines = [
        line for line in content.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    status = "EMPTY_SKELETON" if len(meaningful_lines) == 0 else "IMPLEMENTED"
    return status, content, len(meaningful_lines)


def audit_assets_and_data(root_dir: Path) -> list[str]:
    """Kiểm kê tình trạng tài nguyên âm thanh, ảnh gốc, nhãn YOLO & báo cáo (không dump rác)."""
    lines = []

    # 1. Kiểm kê âm thanh tiếng Việt (assets/audio)
    denom_audio = list((root_dir / "assets/audio/denominations").glob("*.mp3"))
    syllable_audio = list((root_dir / "assets/audio/syllables").glob("*.mp3"))
    lines.append(
        f"- Kho âm thanh tiếng Việt (assets/audio/): "
        f"{len(denom_audio)}/9 file mệnh giá, {len(syllable_audio)}/20 file âm tiết."
    )

    # 2. Kiểm kê ảnh gốc (data/raw)
    raw_dir = root_dir / "data/raw"
    if raw_dir.exists():
        img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        raw_imgs = [p for p in raw_dir.rglob("*") if p.suffix.lower() in img_exts]
        multi_imgs = [p for p in (raw_dir / "multi_note").rglob("*") if p.suffix.lower() in img_exts] if (raw_dir / "multi_note").exists() else []
        lines.append(
            f"- Dữ liệu ảnh gốc (data/raw/): Tổng {len(raw_imgs)} ảnh "
            f"(trong đó thư mục Hard-Case 'multi_note/' có {len(multi_imgs)} ảnh)."
        )

    # 3. Kiểm kê nhãn YOLO (data/annotations)
    ann_dir = root_dir / "data/annotations"
    if ann_dir.exists():
        yolo_txts = list(ann_dir.rglob("*.txt"))
        lines.append(f"- Nhãn YOLO đã sinh (data/annotations/): {len(yolo_txts)} file .txt.")
        review_csv = ann_dir / "review_needed.csv"
        if review_csv.exists():
            with open(review_csv, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            lines.append(f"  + Danh sách cần duyệt tay (review_needed.csv): {len(rows)} ảnh.")

    # 4. Kiểm kê metadata & splits (data/metadata)
    for meta_name in ["metadata.csv", "splits.csv"]:
        meta_file = root_dir / "data/metadata" / meta_name
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                row_count = max(0, sum(1 for _ in f) - 1)
            lines.append(f"- Bảng dữ liệu data/metadata/{meta_name}: ĐÃ TẠO ({row_count} dòng).")
        else:
            lines.append(f"- Bảng dữ liệu data/metadata/{meta_name}: CHƯA TẠO.")

    # 5. Kiểm kê kết quả huấn luyện / đánh giá (artifacts)
    weights = list((root_dir / "artifacts").rglob("*.pt")) if (root_dir / "artifacts").exists() else []
    reports = list((root_dir / "artifacts/reports").glob("*")) if (root_dir / "artifacts/reports").exists() else []
    lines.append(
        f"- Kết quả thực nghiệm (artifacts/): {len(weights)} file trọng số (.pt), "
        f"{len(reports)} tệp báo cáo trong artifacts/reports/."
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
            # Loại bỏ các thư mục cache/venv ngay trong lúc duyệt
            dirs[:] = sorted([d for d in dirs if d not in IGNORE_DIRS])
            for file in sorted(files):
                fp = Path(current_root) / file
                if fp.suffix.lower() in TARGET_EXTENSIONS:
                    candidate_paths.append(fp)

    # Bước 2: Phân tích nội dung và phân loại trạng thái từng tệp
    for fp in candidate_paths:
        rel_path = fp.relative_to(root_dir).as_posix()
        ext = fp.suffix.lower()
        status, content, line_count = classify_general_file(fp, ext)

        record = {
            "rel_path": rel_path,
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

    # Bước 4: Ghi báo cáo tổng hợp & nội dung chi tiết ra file
    output_path = root_dir / OUTPUT_FILE
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(output_path, "w", encoding="utf-8") as out:
        out.write("=" * 75 + "\n")
        out.write("BÁO CÁO TỔNG HỢP TIẾN ĐỘ & MÃ NGUỒN DỰ ÁN: VND_Object_Detection (VNDCash v2)\n")
        out.write(f"Thời điểm xuất: {timestamp}\n")
        out.write("=" * 75 + "\n\n")

        out.write("I. TỔNG QUAN TÌNH HÌNH DỰ ÁN (PROJECT STATUS DASHBOARD)\n")
        out.write("-" * 75 + "\n")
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
            out.write(f"   [OK] {rec['rel_path']} ({rec['line_count']} dòng)\n")
        out.write("\n")

        out.write("3. Danh sách các tệp HIỆN TẠI VẪN ĐANG TRỐNG (Cần tiếp tục triển khai):\n")
        for rec in empty_files:
            out.write(f"   [TRỐNG] {rec['rel_path']}\n")
        out.write("\n")

        out.write("=" * 75 + "\n")
        out.write("II. CHI TIẾT NỘI DUNG CÁC TỆP ĐÃ KHỞI ĐỘNG (IMPLEMENTED FILES)\n")
        out.write("=" * 75 + "\n")
        for rec in implemented_files:
            out.write(f"\n{'=' * 60}\n")
            out.write(f"FILE: {rec['rel_path']}  |  TRẠNG THÁI: {rec['status']}\n")
            out.write(f"{'=' * 60}\n\n")
            out.write(rec["content"].rstrip() + "\n")

        out.write("\n" + "=" * 75 + "\n")
        out.write("III. CHI TIẾT KHUNG GIAO TIẾP CÁC TỆP ĐANG TRỐNG (EMPTY SKELETON FILES)\n")
        out.write("=" * 75 + "\n")
        for rec in empty_files:
            out.write(f"\n{'-' * 60}\n")
            out.write(f"FILE: {rec['rel_path']}  |  TRẠNG THÁI: {rec['status']}\n")
            out.write(f"{'-' * 60}\n")
            out.write(rec["content"].rstrip() + "\n")

    # In tóm tắt trực tiếp ra màn hình Console
    print("=" * 65)
    print("TỔNG KẾT TÌNH HÌNH DỰ ÁN VND_Object_Detection (VNDCash v2)")
    print("=" * 65)
    print(f"Đã khởi động (Có code/cấu hình): {len(implemented_files)}/{total_files} tệp ({pct_done:.1f}%)")
    print(f"Vẫn đang trống (Khung skeleton): {len(empty_files)}/{total_files} tệp")
    print("-" * 65)
    for line in data_audit_lines:
        print(line)
    print("=" * 65)
    print(f"Đã xuất toàn bộ báo cáo & mã nguồn vào: {OUTPUT_FILE}")


if __name__ == "__main__":
    merge_files()