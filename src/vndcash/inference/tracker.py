"""[STACK 03 - Lê Quang Minh Nhật] Ổn định khung hình theo thời gian bằng ByteTrack.

Input:
    - detections (list[dict]): Danh sách đối tượng kèm track_id, class_id, confidence, bbox.
Output:
    - TemporalStabilizer.update(detections) -> list[dict]: Danh sách đối tượng đã được
      lọc nhiễu qua Sliding Window Voting (5 khung hình liên tiếp).

Cơ chế Sliding Window Voting:
    1. ByteTrack (``model.track(..., tracker="bytetrack.yaml")`` ở Stack 04) gán ``track_id``
       cố định cho từng tờ tiền qua các khung hình.
    2. Với mỗi ``track_id``, lưu lịch sử (khung hình, class_id, confidence) trong
       ``window_size`` khung hình gần nhất.
    3. Một tờ tiền chỉ được xuất ra khi mệnh giá thắng phiếu có ít nhất ``min_votes`` phiếu
       trong cửa sổ (vd. 3/5 khung hình). Nhãn xuất ra là mệnh giá thắng phiếu, giúp nhãn
       không nhảy qua lại khi một khung hình bị nhận nhầm.
    4. Hòa phiếu thì chọn mệnh giá có tổng confidence lớn hơn; vẫn hòa thì chọn mệnh giá
       xuất hiện gần nhất.

Mỗi phần tử đầu ra giữ nguyên các khóa của detection gốc (bbox, track_id, ...) và ghi đè:
    - ``class_id`` / ``class_name``: mệnh giá thắng phiếu.
    - ``confidence``: trung bình confidence của các phiếu thuộc mệnh giá thắng.
    - ``votes`` (int): số phiếu của mệnh giá thắng trong cửa sổ.
Detection không có ``track_id`` (chạy không tracking) được trả về nguyên trạng, kèm
``votes = 1``: không thể bỏ phiếu khi không biết hai khung hình có cùng một tờ tiền hay không.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, List, Mapping, Optional, Tuple

from src.vndcash import CLASS_NAMES

DEFAULT_WINDOW_SIZE = 5
DEFAULT_MIN_VOTES = 3

# (chỉ số khung hình, class_id, confidence)
_Vote = Tuple[int, int, float]


class TemporalStabilizer:
    """Bỏ phiếu theo cửa sổ trượt trên từng ``track_id`` để ổn định nhãn mệnh giá."""

    def __init__(self, window_size: int = DEFAULT_WINDOW_SIZE, min_votes: int = DEFAULT_MIN_VOTES):
        if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 1:
            raise ValueError(f"window_size phải là số nguyên >= 1, nhận được: {window_size!r}.")
        if not isinstance(min_votes, int) or isinstance(min_votes, bool) or not 1 <= min_votes <= window_size:
            raise ValueError(
                f"min_votes phải là số nguyên trong [1, window_size={window_size}], "
                f"nhận được: {min_votes!r}."
            )
        self.window_size = window_size
        self.min_votes = min_votes
        self.frame_index = -1
        self._history: Dict[int, Deque[_Vote]] = {}

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "TemporalStabilizer":
        """Tạo từ dict đọc ở configs/inference.yaml (khối ``tracking``, hoặc chính khối đó)."""
        tracking = config.get("tracking", config)
        return cls(
            window_size=int(tracking.get("window_size", DEFAULT_WINDOW_SIZE)),
            min_votes=int(tracking.get("min_votes", DEFAULT_MIN_VOTES)),
        )

    def reset(self) -> None:
        """Xóa toàn bộ lịch sử (vd. khi đổi nguồn camera hoặc bắt đầu video mới)."""
        self.frame_index = -1
        self._history.clear()

    @property
    def active_track_ids(self) -> List[int]:
        """Các track_id còn phiếu trong cửa sổ hiện tại."""
        return sorted(self._history)

    def update(self, detections: Optional[List[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
        """Nạp kết quả của một khung hình và trả về các tờ tiền đã ổn định.

        Gọi đúng một lần cho mỗi khung hình, kể cả khung hình không có detection nào
        (truyền ``[]``) để cửa sổ trượt đúng nhịp thời gian.
        """
        self.frame_index += 1
        oldest_kept = self.frame_index - self.window_size + 1

        untracked: List[Dict[str, Any]] = []
        latest: Dict[int, Mapping[str, Any]] = {}
        for det in detections or []:
            track_id = det.get("track_id")
            if track_id is None:
                untracked.append({**det, "votes": 1})
                continue
            track_id = int(track_id)
            votes = self._history.setdefault(track_id, deque())
            votes.append((self.frame_index, int(det["class_id"]), float(det["confidence"])))
            latest[track_id] = det

        for track_id in list(self._history):
            votes = self._history[track_id]
            while votes and votes[0][0] < oldest_kept:
                votes.popleft()
            if not votes:
                del self._history[track_id]

        stable: List[Dict[str, Any]] = []
        for track_id, det in latest.items():
            class_id, count, mean_conf = self._vote(self._history[track_id])
            if count < self.min_votes:
                continue
            stable.append({
                **det,
                "track_id": track_id,
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "confidence": mean_conf,
                "votes": count,
            })
        return stable + untracked

    @staticmethod
    def _vote(votes: Deque[_Vote]) -> Tuple[int, int, float]:
        """Trả về (class_id thắng, số phiếu, confidence trung bình của các phiếu đó)."""
        tally: Dict[int, List[float]] = {}
        last_seen: Dict[int, int] = {}
        for frame, class_id, conf in votes:
            tally.setdefault(class_id, []).append(conf)
            last_seen[class_id] = frame
        winner = max(tally, key=lambda c: (len(tally[c]), sum(tally[c]), last_seen[c]))
        confs = tally[winner]
        return winner, len(confs), sum(confs) / len(confs)
