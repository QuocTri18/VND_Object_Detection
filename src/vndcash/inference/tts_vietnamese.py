"""[STACK 05 - Nguyễn Quốc Trị] Phát âm thanh tiếng Việt tự nhiên ngoại tuyến (0ms latency).

Input:
    - total_amount (int) hoặc class_name (str).
Output:
    - VietnameseAudioPlayer.speak_amount(amount: int) -> None: Ghép và phát các tệp .mp3
      từ assets/audio/ trong luồng nền (threading) qua pygame.mixer, có chống spam.
"""
