"""Stack 03, 04 & 05: Multi-Banknote Detection, ByteTrack, Cash Counter & TTS."""

from src.vndcash.inference.detector import BanknoteDetector
from src.vndcash.inference.postprocess import (
    amount_to_vietnamese_text,
    process_detections,
)

__all__ = [
    "BanknoteDetector",
    "process_detections",
    "amount_to_vietnamese_text",
]

# Hỗ trợ export bổ sung khi Stack 03 (tracker.py) và Stack 05 (tts_vietnamese.py) hoàn thiện
try:
    from src.vndcash.inference.tracker import TemporalStabilizer  # type: ignore

    __all__.append("TemporalStabilizer")
except ImportError:
    pass

try:
    from src.vndcash.inference.tts_vietnamese import VietnameseAudioPlayer  # type: ignore

    __all__.append("VietnameseAudioPlayer")
except ImportError:
    pass