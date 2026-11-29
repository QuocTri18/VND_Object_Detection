"""Stack 02: YOLOv11 Model Factory."""

from src.vndcash.models.detector_factory import (
    NUM_CLASSES,
    PRETRAINED_WEIGHTS,
    create_yolo_detector,
    load_vndcash_detector,
    resolve_weights,
)

__all__ = [
    "NUM_CLASSES",
    "PRETRAINED_WEIGHTS",
    "create_yolo_detector",
    "load_vndcash_detector",
    "resolve_weights",
]
