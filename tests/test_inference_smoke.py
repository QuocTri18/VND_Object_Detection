"""[Tiêu chuẩn #6] Kiểm thử nhanh luồng suy luận đa tờ tiền, Confidence Gate & cộng tổng tiền.

Cách chạy:
    python tests/test_inference_smoke.py
    pytest tests/test_inference_smoke.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vndcash import CLASS_NAMES, ID_TO_VALUE
from src.vndcash.inference import (
    BanknoteDetector,
    VietnameseAudioPlayer,
    amount_to_vietnamese_text,
    process_detections,
)
from src.vndcash.inference.tts_vietnamese import amount_to_syllable_keys
from src.vndcash.utils import draw_detections


def test_confidence_gate_and_cash_counter() -> None:
    """Kiểm tra lọc ngưỡng >= 0.80, cộng tổng tiền và đếm số lượng từng mệnh giá."""
    mock_detections = [
        {"bbox": [10.0, 20.0, 120.0, 80.0], "class_id": 8, "class_name": "500000", "confidence": 0.95, "track_id": 1},
        {"bbox": [140.0, 25.0, 250.0, 85.0], "class_id": 5, "class_name": "50000", "confidence": 0.88, "track_id": 2},
        {"bbox": [15.0, 100.0, 125.0, 160.0], "class_id": 5, "class_name": "50000", "confidence": 0.81, "track_id": 3},
        # Dự đoán dưới ngưỡng 0.80 -> bắt buộc phải bị loại bỏ
        {"bbox": [150.0, 105.0, 260.0, 165.0], "class_id": 4, "class_name": "20000", "confidence": 0.79, "track_id": 4},
        {"bbox": [20.0, 180.0, 130.0, 240.0], "class_id": 0, "class_name": "1000", "confidence": 0.42, "track_id": None},
    ]

    result = process_detections(mock_detections, conf_threshold=0.80)

    assert len(result["valid_notes"]) == 3, f"Kỳ vọng 3 tờ hợp lệ, nhận được {len(result['valid_notes'])}"
    assert result["total_amount"] == 600_000, f"Kỳ vọng tổng 600,000 VND, nhận được {result['total_amount']}"
    assert result["counts_by_denom"] == {"50000": 2, "500000": 1}
    assert result["state_signature"] == (("50000", 2), ("500000", 1))
    assert result["speech_text"] == "Tổng cộng sáu trăm nghìn đồng"


def test_empty_or_low_confidence_frame() -> None:
    """Kiểm tra khung hình không có tiền hoặc toàn bộ dưới ngưỡng tin cậy."""
    low_conf_only = [
        {"bbox": [0.0, 0.0, 50.0, 50.0], "class_id": 6, "class_name": "100000", "confidence": 0.65, "track_id": 1}
    ]
    res = process_detections(low_conf_only, conf_threshold=0.80)

    assert res["valid_notes"] == []
    assert res["total_amount"] == 0
    assert res["counts_by_denom"] == {}
    assert res["speech_text"] == ""
    assert res["state_signature"] == ()


def test_vietnamese_tts_syllable_decomposition_and_antispam() -> None:
    """Kiểm tra quy tắc ghép âm tiết tiếng Việt, sự tồn tại tệp .mp3 và chống spam."""
    # Kiểm tra các trường hợp ngữ âm đặc biệt của tiếng Việt
    assert amount_to_syllable_keys(15_000) == ["tong_cong", "muoi_10", "lam", "nghin", "dong"]
    assert amount_to_syllable_keys(21_000) == ["tong_cong", "hai", "muoi", "mott", "nghin", "dong"]
    assert amount_to_syllable_keys(105_000) == ["tong_cong", "mot", "tram", "linh", "nam", "nghin", "dong"]
    assert amount_to_syllable_keys(1_650_000) == [
        "tong_cong", "mot", "trieu", "sau", "tram", "nam", "muoi", "nghin", "dong"
    ]
    assert amount_to_vietnamese_text(21_000) == "Tổng cộng hai mươi mốt nghìn đồng"

    player = VietnameseAudioPlayer(cooldown_seconds=60.0, enable_playback=False)
    try:
        # Xác minh toàn bộ tệp âm tiết được ánh xạ đều tồn tại trên đĩa
        for fp in player.get_amount_files(1_650_000):
            assert fp.is_file(), f"Thiếu tệp âm tiết: {fp}"

        # Xác minh đủ 9 tệp âm thanh mệnh giá đơn lẻ
        for denom in CLASS_NAMES:
            denom_fp = player.get_denomination_file(denom)
            assert denom_fp.is_file(), f"Thiếu tệp âm thanh mệnh giá: {denom_fp}"

        # Kiểm tra chống spam: lần 1 đọc -> True; lần 2 cùng trạng thái trong cooldown -> False
        sig1 = (("50000", 1), ("100000", 1))
        assert player.speak_amount(150_000, state_signature=sig1) is True
        assert player.speak_amount(150_000, state_signature=sig1) is False

        # Đổi tổ hợp tờ tiền mới -> phải đọc ngay lập tức
        sig2 = (("50000", 2), ("100000", 1))
        assert player.speak_amount(200_000, state_signature=sig2) is True
    finally:
        player.close()


def test_visualizer_renders_without_mutating_input() -> None:
    """Kiểm tra hàm vẽ HUD giữ nguyên ảnh gốc và xuất đúng kích thước."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = [
        {"bbox": [40, 60, 220, 150], "class_id": 7, "class_name": "200000", "confidence": 0.91, "track_id": 5}
    ]
    processed = process_detections(detections, conf_threshold=0.80)
    rendered = draw_detections(frame, processed, show_hud=True)

    assert rendered.shape == frame.shape
    assert rendered.dtype == np.uint8
    assert np.all(frame == 0), "draw_detections không được phép ghi đè lên frame đầu vào"
    assert np.any(rendered > 0), "Ảnh đầu ra phải có nội dung được vẽ lên"


def test_detector_end_to_end_smoke() -> None:
    """Kiểm thử suy luận thực tế với BanknoteDetector nếu tệp best.pt đã tồn tại."""
    weights_path = PROJECT_ROOT / "artifacts" / "runs" / "yolo11n_vndcash" / "weights" / "best.pt"
    if not weights_path.is_file():
        return

    detector = BanknoteDetector(weights_path=weights_path, device="cpu")
    dummy_frame = np.full((640, 640, 3), 128, dtype=np.uint8)
    raw_preds = detector.predict(dummy_frame, use_tracking=False)
    assert isinstance(raw_preds, list)

    for pred in raw_preds:
        assert set(pred.keys()) == {"bbox", "class_id", "class_name", "confidence", "track_id"}
        assert len(pred["bbox"]) == 4
        assert pred["class_id"] in ID_TO_VALUE


if __name__ == "__main__":
    test_confidence_gate_and_cash_counter()
    test_empty_or_low_confidence_frame()
    test_vietnamese_tts_syllable_decomposition_and_antispam()
    test_visualizer_renders_without_mutating_input()
    test_detector_end_to_end_smoke()
    print("=" * 60)
    print("PASS: Toàn bộ bài kiểm thử tích hợp Stack 04 & Stack 05 thành công!")
    print("=" * 60)