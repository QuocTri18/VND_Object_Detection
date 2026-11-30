"""[STACK 05 - App] Giao diện Web Streamlit nhận diện ảnh nhiều tờ tiền, bảng kê & tổng tiền.

Cách chạy:
    streamlit run app/web_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vndcash.inference import (
    BanknoteDetector,
    VietnameseAudioPlayer,
    process_detections,
)
from src.vndcash.utils import draw_detections, load_yaml

CONFIG_PATH = PROJECT_ROOT / "configs" / "inference.yaml"


@st.cache_resource
def get_detector(weights_path: str, imgsz: int, iou_threshold: float) -> BanknoteDetector:
    """Nạp và lưu đệm mô hình YOLOv11 để tránh khởi tạo lại mỗi lần tương tác UI."""
    return BanknoteDetector(
        weights_path=weights_path,
        imgsz=imgsz,
        conf_threshold=0.25,
        iou_threshold=iou_threshold,
    )


@st.cache_resource
def get_audio_builder() -> VietnameseAudioPlayer:
    """Khởi tạo bộ ghép âm tiết tiếng Việt (không cần mở thiết bị loa phía server)."""
    return VietnameseAudioPlayer.from_config(config_path=CONFIG_PATH, enable_playback=False)


def _discover_available_weights(default_weights: str) -> list[str]:
    """Tìm các tệp trọng số best.pt hiện có trong artifacts/runs/ để người dùng dễ chọn đối chứng."""
    candidates = [default_weights]
    runs_dir = PROJECT_ROOT / "artifacts" / "runs"
    if runs_dir.is_dir():
        for pt_file in sorted(runs_dir.rglob("best.pt")):
            rel = pt_file.relative_to(PROJECT_ROOT).as_posix()
            if rel not in candidates:
                candidates.append(rel)
    return candidates


def main() -> None:
    st.set_page_config(
        page_title="VNDCash v2 - Nhận Diện Đa Tờ Tiền Việt Nam",
        page_icon="💵",
        layout="wide",
    )

    st.title("💵 VNDCash v2: Nhận Diện Đa Mệnh Giá Tiền Giấy Việt Nam")
    st.caption(
        "Hệ thống phát hiện đồng thời nhiều tờ tiền (9 mệnh giá từ 1.000 đến 500.000 VND) "
        "bằng YOLOv11, tích hợp Confidence Gate và Máy tính tiền tiếng Việt."
    )

    cfg = load_yaml(CONFIG_PATH) if CONFIG_PATH.is_file() else {}
    model_cfg = cfg.get("model", {})
    default_weights = str(model_cfg.get("weights_path", "artifacts/runs/yolo11n_vndcash/weights/best.pt"))
    default_conf = float(model_cfg.get("conf_threshold", 0.80))
    imgsz = int(model_cfg.get("imgsz", 640))
    iou_threshold = float(model_cfg.get("iou_threshold", 0.45))

    # --- Thanh điều khiển bên trái (Sidebar) ---
    with st.sidebar:
        st.header("⚙️ Cấu hình Suy luận")
        weight_options = _discover_available_weights(default_weights)
        selected_weights = st.selectbox("Mô hình trọng số (.pt)", options=weight_options, index=0)

        conf_threshold = st.slider(
            "Ngưỡng Confidence Gate",
            min_value=0.50,
            max_value=0.95,
            value=default_conf,
            step=0.05,
            help="Chỉ chấp nhận các tờ tiền có độ tin cậy lớn hơn hoặc bằng ngưỡng này (mặc định 0.80).",
        )
        show_hud = st.checkbox("Hiển thị bảng tổng tiền trên ảnh (HUD)", value=True)
        enable_voice = st.checkbox("Phát giọng đọc tổng tiền tiếng Việt", value=True)

        st.markdown("---")
        st.markdown(
            "**Quy chuẩn vận hành:**\n"
            "- Hỗ trợ nhận diện đồng thời nhiều tờ tiền xếp cạnh hoặc chồng một phần.\n"
            "- Các tờ tiền mờ, lóa sáng dưới ngưỡng tin cậy sẽ tự động bị loại bỏ."
        )

    # Nạp mô hình & bộ tạo âm thanh
    try:
        detector = get_detector(selected_weights, imgsz=imgsz, iou_threshold=iou_threshold)
        audio_builder = get_audio_builder()
    except Exception as exc:
        st.error(f"Không thể khởi tạo mô hình `{selected_weights}`. Chi tiết: {exc}")
        st.stop()

    # --- Khu vực nhập ảnh (Tải tệp hoặc Chụp Camera) ---
    tab_upload, tab_cam = st.tabs(["📁 Tải ảnh lên", "📷 Chụp từ Camera"])
    uploaded_image: Optional[Image.Image] = None

    with tab_upload:
        file_obj = st.file_uploader(
            "Chọn ảnh chứa một hoặc nhiều tờ tiền giấy Việt Nam (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if file_obj is not None:
            uploaded_image = Image.open(file_obj).convert("RGB")

    with tab_cam:
        cam_obj = st.camera_input("Chụp trực tiếp xấp tiền trước Camera")
        if cam_obj is not None:
            uploaded_image = Image.open(cam_obj).convert("RGB")

    if uploaded_image is None:
        st.info("Vui lòng tải lên một bức ảnh hoặc chụp ảnh từ Camera để bắt đầu nhận diện.")
        return

    # Chuyển đổi RGB (PIL) -> BGR (OpenCV) để chạy suy luận
    img_rgb = np.array(uploaded_image)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    with st.spinner("Đang phát hiện và kiểm đếm các tờ tiền..."):
        raw_detections = detector.predict(
            img_bgr,
            use_tracking=False,
            conf_threshold=min(0.25, conf_threshold),
        )
        result = process_detections(raw_detections, conf_threshold=conf_threshold)
        annotated_bgr = draw_detections(img_bgr, result, show_hud=show_hud)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    # --- Hiển thị trực quan 2 cột ---
    col_left, col_right = st.columns([1.35, 1.0], gap="large")

    with col_left:
        st.subheader("🖼️ Kết quả Định vị & Phân loại")
        st.image(annotated_rgb, use_container_width=True)

    with col_right:
        st.subheader("🧾 Bảng Kê Máy Tính Tiền (Cash Counter)")
        total_amount = result["total_amount"]
        valid_notes = result["valid_notes"]
        rejected_count = len(raw_detections) - len(valid_notes)

        m1, m2 = st.columns(2)
        m1.metric("Tổng số tiền hợp lệ", f"{total_amount:,} VND")
        m2.metric("Số tờ tiền đạt ngưỡng", f"{len(valid_notes)} tờ")

        if rejected_count > 0:
            st.caption(
                f"Đã lọc bỏ {rejected_count} vùng nghi ngờ có độ tin cậy < {conf_threshold * 100:.0f}%."
            )

        if valid_notes:
            # 1. Phát âm thanh tiếng Việt trực tiếp trên trình duyệt
            if enable_voice and total_amount > 0:
                st.markdown(f"**🔊 Đọc thành tiếng:** *{result['speech_text']}*")
                mp3_bytes = audio_builder.build_combined_mp3_bytes(total_amount)
                if mp3_bytes:
                    st.audio(mp3_bytes, format="audio/mp3", autoplay=True)

            # 2. Bảng tổng hợp theo từng mệnh giá
            summary_rows = []
            for denom_str, count in result["counts_by_denom"].items():
                denom_val = int(denom_str)
                summary_rows.append(
                    {
                        "Mệnh giá": f"{denom_val:,} VND",
                        "Số lượng": count,
                        "Thành tiền": f"{denom_val * count:,} VND",
                    }
                )
            st.markdown("**Tổng hợp theo mệnh giá:**")
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

            # 3. Bảng chi tiết từng tờ tiền phát hiện được
            detail_rows = []
            for idx, note in enumerate(valid_notes, 1):
                detail_rows.append(
                    {
                        "STT": idx,
                        "Mệnh giá": f"{int(note['class_name']):,} VND",
                        "Độ tin cậy": f"{note['confidence'] * 100:.1f}%",
                        "Tọa độ [x1, y1, x2, y2]": str([round(c, 1) for c in note["bbox"]]),
                    }
                )
            with st.expander("Xem chi tiết từng Bounding Box", expanded=False):
                st.dataframe(pd.DataFrame(detail_rows), use_container_width=True, hide_index=True)
        else:
            st.warning(
                f"Không phát hiện tờ tiền nào đạt ngưỡng tin cậy >= {conf_threshold * 100:.0f}%. "
                "Vui lòng chụp rõ nét hơn, đủ ánh sáng và tránh bị lóa."
            )


if __name__ == "__main__":
    main()