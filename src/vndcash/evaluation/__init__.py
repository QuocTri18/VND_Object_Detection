"""Stack 03: Evaluation, Error Analysis & ByteTrack Stabilization (Lê Quang Minh Nhật)."""

from src.vndcash.evaluation.error_analysis import (
    ERROR_TYPES,
    box_iou,
    build_confusion_matrix,
    export_error_cases,
    load_yolo_labels,
    match_detections,
    parse_yolo_label_line,
    plot_confusion_matrix,
    summarize_records,
)
from src.vndcash.evaluation.metrics import (
    compare_models,
    evaluate_detector,
    extract_det_metrics,
    measure_latency,
    run_name_from_weights,
    summarize_latency,
)

__all__ = [
    "ERROR_TYPES",
    "box_iou",
    "build_confusion_matrix",
    "compare_models",
    "evaluate_detector",
    "export_error_cases",
    "extract_det_metrics",
    "load_yolo_labels",
    "match_detections",
    "measure_latency",
    "parse_yolo_label_line",
    "plot_confusion_matrix",
    "run_name_from_weights",
    "summarize_latency",
    "summarize_records",
]
