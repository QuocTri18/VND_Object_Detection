"""[STACK 04 - Nguyễn Quốc Trị] Confidence Gate (>= 0.80) & Máy tính tiền (Cash Counter).

Input:
    - stable_detections (list[dict]): Kết quả đã qua tracker.py.
    - conf_threshold (float): Ngưỡng tin cậy (mặc định 0.80).
Output:
    - process_detections(...) -> dict:
      {
          'valid_notes': list[dict],
          'total_amount': int,
          'counts_by_denom': dict[str, int],
          'speech_text': str,
          'state_signature': tuple
      }
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from src.vndcash import CLASS_NAMES, ID_TO_VALUE

_DIGITS = {
    0: "không",
    1: "một",
    2: "hai",
    3: "ba",
    4: "bốn",
    5: "năm",
    6: "sáu",
    7: "bảy",
    8: "tám",
    9: "chín",
}


def _read_three_digits(number: int, full_hundreds: bool = False) -> str:
    """Đọc cụm 3 chữ số (0..999) sang tiếng Việt chuẩn ngữ pháp."""
    hundreds = number // 100
    tens = (number % 100) // 10
    ones = number % 10

    parts: List[str] = []

    if hundreds > 0 or full_hundreds:
        parts.append(f"{_DIGITS[hundreds]} trăm")

    if tens == 0:
        if ones > 0 and (hundreds > 0 or full_hundreds):
            parts.append("linh")
    elif tens == 1:
        parts.append("mười")
    else:
        parts.append(f"{_DIGITS[tens]} mươi")

    if ones > 0:
        if ones == 1 and tens >= 2:
            parts.append("mốt")
        elif ones == 5 and tens >= 1:
            parts.append("lăm")
        else:
            parts.append(_DIGITS[ones])

    return " ".join(parts)


def amount_to_vietnamese_text(amount: int) -> str:
    """Chuyển đổi tổng số tiền nguyên (VND) sang chuỗi đọc tiếng Việt tự nhiên."""
    if amount <= 0:
        return ""

    millions = amount // 1_000_000
    thousands = (amount % 1_000_000) // 1_000
    remainder = amount % 1_000

    chunks: List[str] = ["Tổng cộng"]

    if millions > 0:
        chunks.append(f"{_read_three_digits(millions, full_hundreds=False)} triệu")

    if thousands > 0:
        chunks.append(
            f"{_read_three_digits(thousands, full_hundreds=(millions > 0))} nghìn"
        )

    if remainder > 0:
        chunks.append(
            _read_three_digits(
                remainder, full_hundreds=(millions > 0 or thousands > 0)
            )
        )

    chunks.append("đồng")
    return " ".join(chunks)


def process_detections(
    stable_detections: Sequence[Mapping[str, Any]],
    conf_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Áp dụng Confidence Gate và tính tổng tiền cho danh sách tờ tiền phát hiện được.

    Args:
        stable_detections: Danh sách dict từ BanknoteDetector hoặc TemporalStabilizer.
        conf_threshold: Ngưỡng độ tin cậy tối thiểu để chấp nhận tờ tiền (mặc định 0.80).

    Returns:
        Dictionary tổng hợp kết quả suy luận phục vụ Visualizer, CLI, Web App và TTS.
    """
    valid_notes: List[Dict[str, Any]] = []
    denom_counter: Counter[str] = Counter()
    total_amount = 0

    for det in stable_detections:
        conf = float(det.get("confidence", 0.0))
        if conf < conf_threshold:
            continue

        class_id = int(det["class_id"])
        if class_id not in ID_TO_VALUE:
            continue

        class_name = str(det.get("class_name") or CLASS_NAMES[class_id])
        note_value = ID_TO_VALUE[class_id]

        note_record = {
            "bbox": list(det["bbox"]),
            "class_id": class_id,
            "class_name": class_name,
            "value": note_value,
            "confidence": round(conf, 4),
            "track_id": det.get("track_id"),
        }
        valid_notes.append(note_record)
        denom_counter[class_name] += 1
        total_amount += note_value

    # Sắp xếp các tờ tiền hợp lệ từ mệnh giá lớn đến nhỏ (và từ trái sang phải)
    valid_notes.sort(key=lambda item: (-item["value"], item["bbox"][0]))

    # Sắp xếp bảng đếm theo mệnh giá tăng dần (1000 -> 500000)
    counts_by_denom: Dict[str, int] = dict(
        sorted(denom_counter.items(), key=lambda pair: int(pair[0]))
    )

    # Chữ ký trạng thái bất biến (ví dụ: (('20000', 1), ('50000', 2))) dùng chống spam TTS
    state_signature: Tuple[Tuple[str, int], ...] = tuple(counts_by_denom.items())

    speech_text = amount_to_vietnamese_text(total_amount)

    return {
        "valid_notes": valid_notes,
        "total_amount": total_amount,
        "counts_by_denom": counts_by_denom,
        "speech_text": speech_text,
        "state_signature": state_signature,
    }