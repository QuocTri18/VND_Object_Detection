"""[STACK 03 - Nguyễn Trường Tân] Ổn định khung hình theo thời gian bằng ByteTrack.

Input:
    - detections (list[dict]): Danh sách đối tượng kèm track_id, class_id, confidence, bbox.
Output:
    - TemporalStabilizer.update(detections) -> list[dict]: Danh sách đối tượng đã được
      lọc nhiễu qua Sliding Window Voting (5 khung hình liên tiếp).
"""
