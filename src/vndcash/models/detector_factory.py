"""[STACK 02 - Tô Quang Dũng] Khởi tạo kiến trúc YOLOv11n / YOLOv11s.

Input:
    - weights_path (str): Tên mô hình pretrained ('yolo11n.pt', 'yolo11s.pt') hoặc checkpoint.
Output:
    - create_yolo_detector(weights_path: str) -> ultralytics.YOLO: Đối tượng mô hình sẵn sàng train/eval.

Quy tắc nạp trọng số:
    1. Tên nằm trong ``PRETRAINED_WEIGHTS`` (vd. 'yolo11n.pt') và không có file cục bộ cùng tên
       -> Ultralytics tự tải trọng số COCO pretrained (80 lớp) về để fine-tune.
    2. Ngược lại coi là đường dẫn checkpoint ``.pt`` (tuyệt đối, tương đối thư mục hiện tại,
       hoặc tương đối thư mục gốc dự án) -> phải tồn tại, nếu không báo lỗi rõ ràng.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

from src.vndcash import CLASS_NAMES
from src.vndcash.utils.paths import PROJECT_ROOT

if TYPE_CHECKING:  # pragma: no cover - chỉ phục vụ gợi ý kiểu
    from ultralytics import YOLO

PRETRAINED_WEIGHTS = frozenset(
    f"yolo11{size}.pt" for size in ("n", "s", "m", "l", "x")
)
CHECKPOINT_SUFFIX = ".pt"
NUM_CLASSES = len(CLASS_NAMES)


def resolve_weights(weights_path: Union[str, Path]) -> Union[str, Path]:
    """Chuẩn hóa tham số trọng số thành tên pretrained hoặc đường dẫn checkpoint tồn tại.

    Raises:
        ValueError: Tham số rỗng hoặc không phải tệp ``.pt``.
        FileNotFoundError: Đường dẫn checkpoint không tồn tại.
    """
    raw = str(weights_path).strip() if weights_path is not None else ""
    if not raw:
        raise ValueError("weights_path không được để trống (vd. 'yolo11n.pt').")

    candidate = Path(raw)
    if candidate.suffix.lower() != CHECKPOINT_SUFFIX:
        raise ValueError(
            f"Chỉ hỗ trợ trọng số PyTorch '{CHECKPOINT_SUFFIX}', nhận được: '{raw}'."
        )

    for path in (candidate, PROJECT_ROOT / candidate):
        if path.is_file():
            return path.resolve()

    if candidate.name == raw and raw in PRETRAINED_WEIGHTS:
        return raw  # Ultralytics tự tải trọng số pretrained

    raise FileNotFoundError(
        f"Không tìm thấy checkpoint '{raw}'. Dùng một trong {sorted(PRETRAINED_WEIGHTS)} "
        "hoặc đường dẫn tới tệp best.pt đã huấn luyện."
    )


def create_yolo_detector(
    weights_path: Union[str, Path] = "yolo11n.pt",
    expected_num_classes: Optional[int] = None,
) -> "YOLO":
    """Khởi tạo mô hình YOLOv11 phát hiện tiền giấy.

    Args:
        weights_path: 'yolo11n.pt' / 'yolo11s.pt' (pretrained COCO) hoặc đường dẫn checkpoint ``.pt``.
        expected_num_classes: Nếu khác None, kiểm tra số lớp của checkpoint
            (dùng ``NUM_CLASSES`` = 9 khi nạp best.pt đã fine-tune cho VNDCash).

    Returns:
        ultralytics.YOLO ở task 'detect', sẵn sàng gọi ``.train()``, ``.val()``, ``.predict()``.

    Raises:
        ValueError: Tham số sai, checkpoint không phải mô hình detect hoặc sai số lớp.
        FileNotFoundError: Checkpoint không tồn tại.
    """
    from ultralytics import YOLO  # import trễ để package nhẹ khi chỉ dùng hằng số

    resolved = resolve_weights(weights_path)
    model = YOLO(str(resolved), task="detect")

    if model.task != "detect":
        raise ValueError(
            f"Checkpoint '{weights_path}' thuộc task '{model.task}', cần task 'detect'."
        )

    if expected_num_classes is not None:
        num_classes = len(model.names)
        if num_classes != expected_num_classes:
            raise ValueError(
                f"Checkpoint '{weights_path}' có {num_classes} lớp, "
                f"kỳ vọng {expected_num_classes} lớp."
            )

    return model


def load_vndcash_detector(weights_path: Union[str, Path]) -> "YOLO":
    """Nạp checkpoint đã huấn luyện cho VNDCash (bắt buộc đúng 9 mệnh giá, đúng thứ tự).

    Thứ tự tên lớp phải khớp ``CLASS_NAMES`` vì Stack 04/05 ánh xạ class_id -> số tiền
    qua ``ID_TO_VALUE``; sai thứ tự sẽ cộng sai tổng tiền.

    Raises:
        ValueError: Sai số lớp hoặc sai thứ tự tên lớp.
    """
    model = create_yolo_detector(weights_path, expected_num_classes=NUM_CLASSES)
    names = [str(model.names[i]) for i in range(NUM_CLASSES)]
    if names != CLASS_NAMES:
        raise ValueError(
            f"Checkpoint '{weights_path}' có tên lớp {names}, kỳ vọng đúng thứ tự {CLASS_NAMES}."
        )
    return model
