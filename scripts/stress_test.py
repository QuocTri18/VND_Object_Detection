"""Kiểm thử ca khó: so sánh nhiều best.pt trên cùng tập ảnh + 12 kiểu biến đổi.

    python scripts/stress_test.py --weights artifacts/runs/A/weights/best.pt artifacts/runs/B/weights/best.pt

Thước đo chính "đúng tổng": multiset mệnh giá dự đoán == nhãn thật (đúng số tờ, đúng từng tờ).
Dự đoán chạy 1 lần ở conf thấp rồi lọc theo nhiều ngưỡng để hiệu chỉnh Confidence Gate.
Ảnh nền giữ lại (0đ/200đ/500đ, chỉ số chia hết cho 5) đo tỉ lệ báo nhầm.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
for _s in (sys.stdout, sys.stderr):
    _s.reconfigure(encoding="utf-8")

from ultralytics import YOLO  # noqa: E402

from src.vndcash import CLASS_NAMES  # noqa: E402

GATES = (0.25, 0.4, 0.5, 0.6, 0.7, 0.8)
SMALL = {0, 1, 2}  # 1k, 2k, 5k


def rotate(img, deg):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), borderValue=(114, 114, 114))


def occlude(img, boxes):
    """Che 30% chiều dài mỗi tờ tiền (một dải ở đầu tờ) - tờ bị tay/tờ khác che."""
    out = img.copy()
    h, w = img.shape[:2]
    for _, cx, cy, bw, bh in boxes:
        x1, y1, x2, y2 = int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        if bw * w >= bh * h:
            out[y1:y2, x1:x1 + int(0.3 * (x2 - x1))] = 40
        else:
            out[y1:y1 + int(0.3 * (y2 - y1)), x1:x2] = 40
    return out


def small(img):
    """Tờ tiền ở xa: thu nhỏ 40% đặt giữa khung xám."""
    h, w = img.shape[:2]
    s = cv2.resize(img, (int(w * 0.4), int(h * 0.4)), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(img, 114)
    y, x = (h - s.shape[0]) // 2, (w - s.shape[1]) // 2
    canvas[y:y + s.shape[0], x:x + s.shape[1]] = s
    return canvas


def jpeg(img, q=15):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def motion(img, k=15):
    kern = np.zeros((k, k), np.float32)
    kern[k // 2] = 1 / k
    return cv2.filter2D(img, -1, kern)


_rng = np.random.default_rng(0)
PERTURB = {
    "gốc": lambda im, b: im,
    "xoay 30°": lambda im, b: rotate(im, 30),
    "xoay 45°": lambda im, b: rotate(im, 45),
    "xoay 90°": lambda im, b: cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE),
    "lộn ngược 180°": lambda im, b: cv2.rotate(im, cv2.ROTATE_180),
    "mờ (gauss 9)": lambda im, b: cv2.GaussianBlur(im, (9, 9), 0),
    "mờ chuyển động": lambda im, b: motion(im),
    "tối (x0.35)": lambda im, b: cv2.convertScaleAbs(im, alpha=0.35),
    "cháy sáng": lambda im, b: cv2.convertScaleAbs(im, alpha=1.6, beta=60),
    "nhiễu hạt": lambda im, b: np.clip(im + _rng.normal(0, 20, im.shape), 0, 255).astype(np.uint8),
    "JPEG q15": lambda im, b: jpeg(im),
    "nhỏ/xa (40%)": lambda im, b: small(im),
    "che 30%": occlude,
}


def load_split(data_dir, split):
    items = []
    for img in sorted((data_dir / "images" / split).glob("*")):
        lbl = data_dir / "labels" / split / (img.stem + ".txt")
        boxes = [tuple(map(float, ln.split())) for ln in lbl.read_text().splitlines() if ln.strip()]
        if boxes:
            items.append((img, [(int(b[0]), *b[1:]) for b in boxes]))
    return items


def make_pairs(items, imgs, n=400, seed=0):
    """Ảnh 2 tờ: ghép ngang/dọc 2 ảnh 1 tờ khác mệnh giá (dataset gần như không có ảnh 2 tờ thật).
    Một nửa số cặp chứa ít nhất một tờ 1k/2k/5k. -> (ảnh, boxes theo tọa độ ảnh ghép)."""
    rng = np.random.default_rng(seed)
    singles = [i for i, (_, b) in enumerate(items) if len(b) == 1]
    small_ones = [i for i in singles if items[i][1][0][0] in SMALL]
    out = []
    while len(out) < n:
        a = int(rng.choice(small_ones if len(out) % 2 == 0 else singles))
        b = int(rng.choice(singles))
        if items[a][1][0][0] == items[b][1][0][0]:
            continue
        ia, ib = imgs[a], imgs[b]
        horiz = rng.random() < 0.5
        if horiz:  # cùng chiều cao
            ib = cv2.resize(ib, (int(ib.shape[1] * ia.shape[0] / ib.shape[0]), ia.shape[0]))
            im, total = np.hstack([ia, ib]), ia.shape[1] + ib.shape[1]
            boxes = [(c, cx * ia.shape[1] / total, cy, bw * ia.shape[1] / total, bh) for c, cx, cy, bw, bh in items[a][1]]
            boxes += [(c, (ia.shape[1] + cx * ib.shape[1]) / total, cy, bw * ib.shape[1] / total, bh) for c, cx, cy, bw, bh in items[b][1]]
        else:  # cùng chiều rộng
            ib = cv2.resize(ib, (ia.shape[1], int(ib.shape[0] * ia.shape[1] / ib.shape[1])))
            im, total = np.vstack([ia, ib]), ia.shape[0] + ib.shape[0]
            boxes = [(c, cx, cy * ia.shape[0] / total, bw, bh * ia.shape[0] / total) for c, cx, cy, bw, bh in items[a][1]]
            boxes += [(c, cx, (ia.shape[0] + cy * ib.shape[0]) / total, bw, bh * ib.shape[0] / total) for c, cx, cy, bw, bh in items[b][1]]
        out.append((im, boxes))
    return out


def predict(model, images, conf, imgsz):
    """-> list of [(cls, conf)] ; agnostic NMS như BanknoteDetector."""
    out = []
    for i in range(0, len(images), 32):
        for r in model.predict(images[i:i + 32], conf=conf, iou=0.45, imgsz=imgsz, agnostic_nms=True, verbose=False):
            out.append(list(zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist())))
    return out


def exact(preds, gts, gate, mask=None):
    ok = n = 0
    for i, (p, g) in enumerate(zip(preds, gts)):
        if mask is not None and not mask[i]:
            continue
        n += 1
        ok += Counter(c for c, s in p if s >= gate) == Counter(g)
    return 100.0 * ok / max(n, 1)


def confusions(preds, gts, gate):
    """Cặp (thật -> đoán) trên ảnh sai, so theo multiset (tờ thiếu/thừa ghi 'không có')."""
    errs = Counter()
    for p, g in zip(preds, gts):
        pc, gc = Counter(c for c, s in p if s >= gate), Counter(g)
        miss, extra = list((gc - pc).elements()), list((pc - gc).elements())
        for k in range(max(len(miss), len(extra))):
            a = CLASS_NAMES[miss[k]] if k < len(miss) else "không có"
            b = CLASS_NAMES[extra[k]] if k < len(extra) else "bỏ sót"
            errs[f"{a} → {b}"] += 1
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data", default="data/processed/vnd_merged")
    ap.add_argument("--split", default="test")
    ap.add_argument("--gate", type=float, default=0.5, help="ngưỡng dùng cho bảng biến đổi")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0, help="chỉ lấy N ảnh (chạy thử nhanh)")
    ap.add_argument("--out", default="artifacts/reports/stress_test.md")
    args = ap.parse_args()

    items = load_split(PROJECT_ROOT / args.data, args.split)
    if args.limit:
        items = items[:: max(1, len(items) // args.limit)]
    imgs = [cv2.imread(str(p)) for p, _ in items]
    n_real = len(items)
    pairs = make_pairs(items, imgs)
    imgs += [im for im, _ in pairs]
    items += [(None, b) for _, b in pairs]
    gts = [[b[0] for b in boxes] for _, boxes in items]
    real = [i < n_real for i in range(len(items))]
    has_small = [r and bool(SMALL & set(g)) for r, g in zip(real, gts)]
    two = [not r for r in real]
    multi = [r and len(g) >= 3 for r, g in zip(real, gts)]
    bg = [cv2.imread(str(p)) for f in ("000000", "000200", "000500")
          for p in sorted((PROJECT_ROOT / "data/raw" / f).glob("*.png")) if int(p.stem.rsplit("_", 1)[1]) % 5 == 0]

    lines = [f"# Kiểm thử ca khó ({args.split}: {n_real} ảnh thật, {sum(has_small)} ảnh có 1k/2k/5k, "
             f"{sum(two)} ảnh 2 tờ ghép từ ảnh 1 tờ, {sum(multi)} ảnh ≥3 tờ; {len(bg)} ảnh nền)\n",
             "Chỉ số: % ảnh **đúng tổng** (đúng số tờ và đúng mệnh giá từng tờ).\n"]
    for w in args.weights:
        name = Path(w).parent.parent.name
        model = YOLO(w)
        print(f"== {name}", flush=True)
        clean = predict(model, imgs, 0.1, args.imgsz)
        bg_pred = predict(model, bg, 0.1, args.imgsz)
        lines += [f"\n## {name}\n", "| Ngưỡng conf | Ảnh thật | Có 1k/2k/5k | 2 tờ (ghép) | ≥3 tờ | Ảnh nền bị báo nhầm |",
                  "|---|---|---|---|---|---|"]
        for gate in GATES:
            fp = 100.0 * sum(any(s >= gate for _, s in p) for p in bg_pred) / max(len(bg), 1)
            lines.append(f"| {gate} | {exact(clean, gts, gate, real):.1f} | {exact(clean, gts, gate, has_small):.1f} | "
                         f"{exact(clean, gts, gate, two):.1f} | {exact(clean, gts, gate, multi):.1f} | {fp:.1f} |")
        lines += [f"\n**Biến đổi khó** (ngưỡng {args.gate}):\n", "| Biến đổi | Ảnh thật | Có 1k/2k/5k | 2 tờ (ghép) |", "|---|---|---|---|"]
        for pname, fn in PERTURB.items():
            pp = clean if pname == "gốc" else predict(model, [fn(im, b) for im, (_, b) in zip(imgs, items)], 0.1, args.imgsz)
            row = f"| {pname} | {exact(pp, gts, args.gate, real):.1f} | {exact(pp, gts, args.gate, has_small):.1f} | {exact(pp, gts, args.gate, two):.1f} |"
            lines.append(row)
            print(row, flush=True)
        top = confusions(clean, gts, args.gate).most_common(8)
        lines += ["\nLỗi hay gặp nhất trên ảnh gốc (thật → đoán): " + ", ".join(f"{k} ({v})" for k, v in top)]

    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
