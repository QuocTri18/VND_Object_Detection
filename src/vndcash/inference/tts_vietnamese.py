"""[STACK 05 - Nguyễn Quốc Trị] Phát âm thanh tiếng Việt tự nhiên ngoại tuyến (0ms latency).

Input:
    - total_amount (int) hoặc class_name (str).
Output:
    - VietnameseAudioPlayer.speak_amount(amount: int) -> None: Ghép và phát các tệp .mp3
      từ assets/audio/ trong luồng nền (threading) qua pygame.mixer, có chống spam.
"""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence, Union

from src.vndcash.utils.config import load_yaml
from src.vndcash.utils.logger import get_logger
from src.vndcash.utils.paths import PROJECT_ROOT

logger = get_logger(__name__)

_DIGIT_KEYS = {
    0: "khong",
    1: "mot",
    2: "hai",
    3: "ba",
    4: "bon",
    5: "nam",
    6: "sau",
    7: "bay",
    8: "tam",
    9: "chin",
}


def _three_digits_to_syllable_keys(number: int, full_hundreds: bool = False) -> List[str]:
    """Chuyển cụm 3 chữ số (0..999) thành danh sách khóa tệp âm tiết trong assets/audio/syllables/."""
    hundreds = number // 100
    tens = (number % 100) // 10
    ones = number % 10

    keys: List[str] = []

    if hundreds > 0 or full_hundreds:
        keys.extend([_DIGIT_KEYS[hundreds], "tram"])

    if tens == 0:
        if ones > 0 and (hundreds > 0 or full_hundreds):
            keys.append("linh")
    elif tens == 1:
        keys.append("muoi_10")
    else:
        keys.extend([_DIGIT_KEYS[tens], "muoi"])

    if ones > 0:
        if ones == 1 and tens >= 2:
            keys.append("mott")  # "mốt" (vd: hai mươi mốt)
        elif ones == 5 and tens >= 1:
            keys.append("lam")   # "lăm" (vd: mười lăm, hai mươi lăm)
        else:
            keys.append(_DIGIT_KEYS[ones])

    return keys


def amount_to_syllable_keys(amount: int) -> List[str]:
    """Chuyển đổi tổng số tiền (VND) thành chuỗi khóa âm tiết khớp với assets/audio/syllables/*.mp3."""
    if amount <= 0:
        return []

    millions = amount // 1_000_000
    thousands = (amount % 1_000_000) // 1_000
    remainder = amount % 1_000

    keys: List[str] = ["tong_cong"]

    if millions > 0:
        keys.extend(_three_digits_to_syllable_keys(millions, full_hundreds=False))
        keys.append("trieu")

    if thousands > 0:
        keys.extend(
            _three_digits_to_syllable_keys(thousands, full_hundreds=(millions > 0))
        )
        keys.append("nghin")

    if remainder > 0:
        keys.extend(
            _three_digits_to_syllable_keys(
                remainder, full_hundreds=(millions > 0 or thousands > 0)
            )
        )

    keys.append("dong")
    return keys


def _strip_id3v2_header(mp3_bytes: bytes) -> bytes:
    """Loại bỏ phần header ID3v2 đầu tệp MP3 để ghép nối nhiều âm tiết mượt mà."""
    if len(mp3_bytes) >= 10 and mp3_bytes[:3] == b"ID3":
        size = (
            ((mp3_bytes[6] & 0x7F) << 21)
            | ((mp3_bytes[7] & 0x7F) << 14)
            | ((mp3_bytes[8] & 0x7F) << 7)
            | (mp3_bytes[9] & 0x7F)
        )
        offset = 10 + size
        if offset < len(mp3_bytes):
            return mp3_bytes[offset:]
    return mp3_bytes


class VietnameseAudioPlayer:
    """Bộ phát giọng đọc tiếng Việt ngoại tuyến đa luồng kèm cơ chế chống spam."""

    def __init__(
        self,
        audio_dir: Union[str, Path] = PROJECT_ROOT / "assets" / "audio",
        cooldown_seconds: float = 3.0,
        enable_cash_counter: bool = True,
        enable_playback: bool = True,
    ) -> None:
        base_dir = Path(audio_dir)
        if not base_dir.is_absolute():
            base_dir = (PROJECT_ROOT / base_dir).resolve()

        self.audio_dir = base_dir
        self.denom_dir = self.audio_dir / "denominations"
        self.syllable_dir = self.audio_dir / "syllables"
        self.cooldown_seconds = float(cooldown_seconds)
        self.enable_cash_counter = bool(enable_cash_counter)

        self._last_signature: Optional[Any] = None
        self._last_spoken_time: float = 0.0
        self._state_lock = threading.Lock()
        self._play_queue: queue.Queue[Optional[List[Path]]] = queue.Queue(maxsize=1)
        self._mixer_ready = False

        if enable_playback:
            self._init_mixer()

        self._worker = threading.Thread(target=self._playback_loop, daemon=True)
        self._worker.start()

    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Path] = PROJECT_ROOT / "configs" / "inference.yaml",
        enable_playback: bool = True,
    ) -> "VietnameseAudioPlayer":
        """Khởi tạo VietnameseAudioPlayer từ tệp cấu hình YAML."""
        cfg_file = Path(config_path)
        if not cfg_file.is_absolute():
            cfg_file = (PROJECT_ROOT / cfg_file).resolve()

        cfg = load_yaml(cfg_file)
        tts_cfg = cfg.get("tts", {})
        return cls(
            audio_dir=tts_cfg.get("audio_dir", "assets/audio"),
            cooldown_seconds=float(tts_cfg.get("cooldown_seconds", 3.0)),
            enable_cash_counter=bool(tts_cfg.get("enable_cash_counter", True)),
            enable_playback=enable_playback,
        )

    def _init_mixer(self) -> None:
        """Khởi tạo pygame.mixer an toàn (không làm crash nếu chạy trên máy không có card âm thanh)."""
        try:
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._mixer_ready = True
        except Exception as exc:
            self._mixer_ready = False
            logger.warning("Không thể khởi tạo thiết bị âm thanh pygame.mixer (%s). Chạy ở chế độ im lặng.", exc)

    def get_denomination_file(self, class_name: str) -> Path:
        """Lấy đường dẫn tệp .mp3 của một mệnh giá đơn lẻ (vd. '50000' -> denominations/50000.mp3)."""
        return self.denom_dir / f"{str(class_name).strip()}.mp3"

    def get_amount_files(self, amount: int) -> List[Path]:
        """Lấy danh sách đường dẫn các tệp .mp3 âm tiết tương ứng với tổng số tiền."""
        keys = amount_to_syllable_keys(int(amount))
        return [self.syllable_dir / f"{k}.mp3" for k in keys]

    def build_combined_mp3_bytes(self, amount: int) -> bytes:
        """Ghép các tệp âm tiết thành một luồng byte MP3 duy nhất (dùng cho Streamlit st.audio)."""
        files = self.get_amount_files(amount)
        chunks: List[bytes] = []
        for idx, fp in enumerate(files):
            if not fp.is_file():
                continue
            raw = fp.read_bytes()
            chunks.append(raw if idx == 0 else _strip_id3v2_header(raw))
        return b"".join(chunks)

    def should_speak(self, state_signature: Any, force: bool = False) -> bool:
        """Kiểm tra điều kiện chống spam dựa trên chữ ký trạng thái và cooldown_seconds."""
        if force:
            return True
        now = time.monotonic()
        with self._state_lock:
            if state_signature != self._last_signature:
                return True
            if (now - self._last_spoken_time) >= self.cooldown_seconds:
                return True
            return False

    def reset_state(self) -> None:
        """Xóa vết trạng thái đã đọc (khi khung hình không còn tờ tiền nào)."""
        with self._state_lock:
            self._last_signature = None

    def _enqueue_files(self, file_paths: Sequence[Path], state_signature: Any) -> bool:
        existing = [p for p in file_paths if p.is_file()]
        if not existing:
            return False

        with self._state_lock:
            self._last_signature = state_signature
            self._last_spoken_time = time.monotonic()

        # Giữ luôn yêu cầu mới nhất trong hàng đợi để tránh dồn ứ độ trễ
        try:
            while True:
                self._play_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            self._play_queue.put_nowait(existing)
            return True
        except queue.Full:
            return False

    def speak_denomination(
        self,
        class_name: str,
        force: bool = False,
    ) -> bool:
        """Phát giọng đọc một mệnh giá đơn lẻ (vd. '50000' -> 'Năm nghìn/Năm mươi nghìn đồng')."""
        denom = str(class_name).strip()
        signature = ("single", denom)
        if not self.should_speak(signature, force=force):
            return False
        mp3_file = self.get_denomination_file(denom)
        return self._enqueue_files([mp3_file], state_signature=signature)

    def speak_amount(
        self,
        amount: int,
        state_signature: Optional[Any] = None,
        force: bool = False,
    ) -> bool:
        """Phát giọng đọc tổng số tiền (Cash Counter) trong luồng nền."""
        total = int(amount)
        if total <= 0:
            self.reset_state()
            return False

        sig = state_signature if state_signature is not None else ("amount", total)
        if not self.should_speak(sig, force=force):
            return False

        files = self.get_amount_files(total)
        return self._enqueue_files(files, state_signature=sig)

    def _playback_loop(self) -> None:
        """Luồng nền phát lần lượt từng tệp .mp3 trong danh sách."""
        while True:
            playlist = self._play_queue.get()
            if playlist is None:
                break
            if not self._mixer_ready:
                continue

            try:
                import pygame

                for mp3_path in playlist:
                    pygame.mixer.music.load(str(mp3_path))
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.015)
            except Exception as exc:
                logger.debug("Lỗi phát âm thanh nền: %s", exc)

    def close(self) -> None:
        """Dừng luồng phát âm thanh sạch sẽ khi thoát ứng dụng."""
        try:
            self._play_queue.put_nowait(None)
        except queue.Full:
            pass