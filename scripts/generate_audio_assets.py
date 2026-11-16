"""[STACK 05 - Nguyễn Quốc Trị] Tạo bộ tài nguyên âm thanh tiếng Việt tự nhiên ngoại tuyến.

Cơ chế kép chống lỗi mạng/rate-limit:
1. Ưu tiên Microsoft Edge Neural TTS (vi-VN-HoaiMyNeural).
2. Tự động chuyển sang Google TTS (gTTS - lang='vi') nếu server Edge từ chối kết nối.
3. Tự động bỏ qua (Resume) các tệp .mp3 đã tạo hợp lệ trước đó.

Cách chạy:
    python scripts/generate_audio_assets.py
"""

import asyncio
import random
import sys
from pathlib import Path
import edge_tts
from gtts import gTTS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

VOICE = "vi-VN-HoaiMyNeural"
RATE = "+0%"

DENOMINATION_PHRASES = {
    "1000": "Một nghìn đồng.",
    "2000": "Hai nghìn đồng.",
    "5000": "Năm nghìn đồng.",
    "10000": "Mười nghìn đồng.",
    "20000": "Hai mươi nghìn đồng.",
    "50000": "Năm mươi nghìn đồng.",
    "100000": "Một trăm nghìn đồng.",
    "200000": "Hai trăm nghìn đồng.",
    "500000": "Năm trăm nghìn đồng.",
}

SYLLABLE_PHRASES = {
    "tong_cong": "Tổng cộng.",
    "khong": "không.",
    "mot": "một.",
    "mott": "mốt.",
    "hai": "hai.",
    "ba": "ba.",
    "bon": "bốn.",
    "nam": "năm.",
    "lam": "lăm.",
    "sau": "sáu.",
    "bay": "bảy.",
    "tam": "tám.",
    "chin": "chín.",
    "linh": "linh.",
    "muoi_10": "mười.",
    "muoi": "mươi.",
    "tram": "trăm.",
    "nghin": "nghìn.",
    "trieu": "triệu.",
    "dong": "đồng.",
}


async def synthesize_resilient(text: str, output_path: Path) -> None:
    # 1. Bỏ qua nếu tệp đã tồn tại và hợp lệ (> 500 bytes)
    if output_path.exists() and output_path.stat().st_size > 500:
        print(f"  [SKIP] Đã tồn tại: {output_path.relative_to(PROJECT_ROOT)}")
        return

    # Xóa tệp rỗng nếu bị lỗi từ lần chạy trước
    if output_path.exists():
        output_path.unlink()

    # 2. Thử tạo bằng Edge TTS (tối đa 2 lần với độ trễ ngẫu nhiên)
    for attempt in range(1, 3):
        try:
            communicate = edge_tts.Communicate(text=text, voice=VOICE, rate=RATE)
            await communicate.save(str(output_path))
            if output_path.exists() and output_path.stat().st_size > 500:
                print(f"  [OK - EdgeTTS] {output_path.relative_to(PROJECT_ROOT)}  ->  \"{text}\"")
                await asyncio.sleep(random.uniform(1.0, 2.0))
                return
        except Exception:
            await asyncio.sleep(1.5)

    # 3. Fallback tự động sang Google TTS (gTTS) nếu Microsoft chặn WebSocket
    try:
        tts = gTTS(text=text, lang="vi", slow=False)
        tts.save(str(output_path))
        if output_path.exists() and output_path.stat().st_size > 500:
            print(f"  [OK - gTTS]    {output_path.relative_to(PROJECT_ROOT)}  ->  \"{text}\"")
            await asyncio.sleep(0.3)
            return
    except Exception as e:
        raise RuntimeError(f"Cả EdgeTTS và gTTS đều thất bại với '{text}': {e}")


async def main() -> None:
    denom_dir = PROJECT_ROOT / "assets" / "audio" / "denominations"
    syllable_dir = PROJECT_ROOT / "assets" / "audio" / "syllables"

    denom_dir.mkdir(parents=True, exist_ok=True)
    syllable_dir.mkdir(parents=True, exist_ok=True)

    print("Đang khởi tạo kho giọng đọc tiếng Việt ngoại tuyến...\n")

    print("--- 1. Tạo âm thanh 9 mệnh giá ---")
    for key, phrase in DENOMINATION_PHRASES.items():
        await synthesize_resilient(phrase, denom_dir / f"{key}.mp3")

    print("\n--- 2. Tạo âm tiết ghép số tiền (Cash Counter) ---")
    for key, phrase in SYLLABLE_PHRASES.items():
        await synthesize_resilient(phrase, syllable_dir / f"{key}.mp3")

    print("\nHoàn tất tạo trọn bộ 29 tệp âm thanh tiếng Việt ngoại tuyến!")


if __name__ == "__main__":
    asyncio.run(main())