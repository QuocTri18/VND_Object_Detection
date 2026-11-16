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
