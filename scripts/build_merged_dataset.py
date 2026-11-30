"""Tải & gộp nhiều dataset tiền Việt trên Roboflow Universe thành 1 dataset YOLO 9 lớp.

    $env:ROBOFLOW_API_KEY="..."; python scripts/build_merged_dataset.py

Kết quả: data/processed/vnd_merged/{images,labels}/{train,val,test} + data.yaml.
- Tên lớp mỗi nguồn ("1k", "10 000 VND", "010000", ...) được quy về 9 mệnh giá của dự án.
- Dòng polygon -> bbox; bỏ box rác (cạnh < 1% ảnh).
- Chống rò rỉ: ảnh cùng gốc Roboflow (tiền tố trước ".rf.") hoặc trùng dHash được gom một
  nhóm, cả nhóm vào cùng một tập. Tập test chỉ chứa ảnh chưa từng thấy khi train.
"""

import hashlib
import os
import random
import re
import shutil
import sys
from pathlib import Path

import cv2
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.vndcash import CLASS_NAMES  # noqa: E402
from src.vndcash.training.yolo_trainer import polygon_line_to_bbox  # noqa: E402

# (workspace, project, version) - version None = mới nhất
SOURCES = [
    ("anng-ismb4", "vietnamese-currency-lgi9i-sl5x1", 10),
    ("dominic287", "vnd_detection-tiizn", None),
    ("minh-nht-nguyn-tn", "vietnam-money-recognize", None),
    ("money-recognition", "banknotes-recognition", 1),
    ("objectdetection-7fy5g", "vbn", 6),
    ("detectobject-e9sii", "1000vnd", None),
    ("detectobject-e9sii", "2000vnd", None),
    ("detectobject-e9sii", "5000vnd", None),
    ("detectobject-e9sii", "10000vnd", None),
    ("detectobject-e9sii", "20000vnd", None),
]
DOWNLOAD_DIR = PROJECT_ROOT / "data" / "external"
OUT_DIR = PROJECT_ROOT / "data" / "processed" / "vnd_merged"
VALUE_TO_ID = {int(n): i for i, n in enumerate(CLASS_NAMES)}
MIN_SIDE = 0.01
SPLIT = (0.80, 0.10, 0.10)


def name_to_class_id(name):
    """'1k' / '10 000 VND' / '010000' / '20000vnd' -> class_id; None nếu không phải mệnh giá."""
    s = re.sub(r"[\s.,_]|vnd|đ", "", str(name).lower())
    m = re.fullmatch(r"(\d+)(k?)", s)
    if not m:
        return None
    value = int(m.group(1)) * (1000 if m.group(2) else 1)
    return VALUE_TO_ID.get(value)


def label_lines(label_file, names):
    out = []
    for ln in label_file.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) < 5:
            continue
        cid = name_to_class_id(names[int(parts[0])])
        if cid is None:
            continue
        box = ln if len(parts) == 5 else polygon_line_to_bbox(ln)
        _, cx, cy, w, h = box.split()
        if float(w) < MIN_SIDE or float(h) < MIN_SIDE:
            continue
        out.append(f"{cid} {cx} {cy} {w} {h}")
    return out


def dhash(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).tobytes()


def download():
    from roboflow import Roboflow

    rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
    dirs = []
    for ws, proj, ver in SOURCES:
        target = DOWNLOAD_DIR / f"{ws}__{proj}"
        if not (target / "data.yaml").is_file():
            project = rf.workspace(ws).project(proj)
            ver = ver or max(int(v.version) for v in project.versions())
            project.version(ver).download("yolov11", location=str(target), overwrite=True)
        dirs.append(target)
    return dirs


def collect(src_dirs):
    """-> list of (group_key, image_path, lines). Bỏ ảnh không còn nhãn hợp lệ nào."""
    items, unknown = [], set()
    for d in src_dirs:
        names = yaml.safe_load((d / "data.yaml").read_text(encoding="utf-8"))["names"]
        names = list(names.values()) if isinstance(names, dict) else names
        unknown |= {f"{d.name}:{n}" for n in names if name_to_class_id(n) is None}
        for img in d.rglob("images/*"):
            lbl = img.parent.parent / "labels" / (img.stem + ".txt")
            if not lbl.is_file():
                continue
            lines = label_lines(lbl, names)
            if lines:
                items.append((f"{d.name}/{img.name.split('.rf.')[0]}", img, lines))
    if unknown:
        print("Bỏ các lớp không phải mệnh giá:", sorted(unknown))
    return items


def group_and_split(items, seed=42):
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen = {}
    for i, (key, img, _) in enumerate(items):
        for k in (key, dhash(img)):
            if k is None:
                continue
            if k in first_seen:
                parent[find(i)] = find(first_seen[k])
            else:
                first_seen[k] = i
    groups = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)
    roots = sorted(groups)
    random.Random(seed).shuffle(roots)
    n = len(roots)
    cut1, cut2 = int(n * SPLIT[0]), int(n * (SPLIT[0] + SPLIT[1]))
    split_of = {}
    for rank, r in enumerate(roots):
        split = "train" if rank < cut1 else "val" if rank < cut2 else "test"
        for i in groups[r]:
            split_of[i] = split
    return split_of, len(groups)


def main():
    if "ROBOFLOW_API_KEY" not in os.environ:
        raise SystemExit("Thiếu biến môi trường ROBOFLOW_API_KEY.")
    items = collect(download())
    split_of, n_groups = group_and_split(items)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    counts = {s: [0] * len(CLASS_NAMES) for s in ("train", "val", "test")}
    n_img = {s: 0 for s in counts}
    for i, (key, img, lines) in enumerate(items):
        split = split_of[i]
        stem = hashlib.md5(str(img).encode()).hexdigest()[:10] + "_" + img.stem[:60]
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, OUT_DIR / "images" / split / (stem + img.suffix))
        (OUT_DIR / "labels" / split / (stem + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
        n_img[split] += 1
        for ln in lines:
            counts[split][int(ln.split()[0])] += 1
    # Ảnh nền nhãn rỗng (không tiền / tờ 200đ / 500đ) để model không gán 200đ thành 200k.
    # Ảnh có chỉ số chia hết cho 5 được giữ lại cho scripts/stress_test.py.
    n_bg = 0
    for folder in ("000000", "000200", "000500"):
        for img in sorted((PROJECT_ROOT / "data" / "raw" / folder).glob("*.png")):
            if int(img.stem.rsplit("_", 1)[1]) % 5:
                shutil.copy2(img, OUT_DIR / "images" / "train" / f"bg_{img.name}")
                (OUT_DIR / "labels" / "train" / f"bg_{img.stem}.txt").touch()
                n_bg += 1
    print(f"Thêm {n_bg} ảnh nền vào train.")
    data = {"path": OUT_DIR.as_posix(), "train": "images/train", "val": "images/val",
            "test": "images/test", "nc": len(CLASS_NAMES), "names": dict(enumerate(CLASS_NAMES))}
    (OUT_DIR / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"{len(items)} ảnh, {n_groups} nhóm độc lập -> {OUT_DIR}")
    for s in counts:
        print(f"  {s:5s} {n_img[s]:5d} ảnh | box/lớp: " + " ".join(f"{CLASS_NAMES[c]}={v}" for c, v in enumerate(counts[s])))


if __name__ == "__main__":
    main()
