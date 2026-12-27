"""Streamlit web app for preliminary scoliosis screening."""

from __future__ import annotations

import io
import math
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image
from streamlit.runtime import exists as streamlit_runtime_exists

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "pose_landmarker_lite.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"


@st.cache_resource(show_spinner=False)
def ensure_landmarker():
    MODEL_DIR.mkdir(exist_ok=True)
    if not MODEL_PATH.exists():
        with st.spinner("กำลังดาวน์โหลดโมเดล MediaPipe ครั้งแรก..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    base_options = mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def _distance(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def analyze_image(image_bytes: bytes) -> tuple[dict[str, float | str], Image.Image]:
    """Detect body landmarks, calculate posture metrics, and draw an overlay."""
    rgb = np.asarray(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
    detection = ensure_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not detection.pose_landmarks:
        raise ValueError("ไม่พบร่างกายในภาพ กรุณาถ่ายภาพที่เห็นลำตัวชัดเจน")

    landmarks = detection.pose_landmarks[0]
    required = {11: landmarks[11], 12: landmarks[12], 23: landmarks[23], 24: landmarks[24]}
    visibility = [getattr(point, "visibility", 0) or 0 for point in required.values()]
    if min(visibility) < 0.5:
        raise ValueError("จุดไหล่หรือสะโพกไม่ชัดเจน กรุณาถ่ายใหม่โดยเห็นลำตัวเต็มตัว")

    shoulder_width = max(_distance(required[11], required[12]), 0.08)
    hip_width = max(_distance(required[23], required[24]), 0.08)
    shoulder = abs(required[11].y - required[12].y) / shoulder_width * 100
    hip = abs(required[23].y - required[24].y) / hip_width * 100
    shoulder_angle = math.degrees(math.atan2(abs(required[11].y - required[12].y), abs(required[11].x - required[12].x)))
    hip_angle = math.degrees(math.atan2(abs(required[23].y - required[24].y), abs(required[23].x - required[24].x)))
    angle = max(shoulder_angle, hip_angle)
    shoulder_mid_x = (required[11].x + required[12].x) / 2
    hip_mid_x = (required[23].x + required[24].x) / 2
    shift = abs(shoulder_mid_x - hip_mid_x) / shoulder_width * 100

    risk = shoulder >= 8 or hip >= 8 or angle >= 6 or shift >= 8
    warn = shoulder >= 3 or hip >= 3 or angle >= 3 or shift >= 3
    if risk:
        level, title = "เสี่ยงสูง", "ควรปรึกษาผู้เชี่ยวชาญ"
        message = "พบความไม่สมมาตรค่อนข้างชัด ควรถ่ายซ้ำในท่าตรงและพิจารณาปรึกษาผู้เชี่ยวชาญ"
    elif warn:
        level, title = "เฝ้าระวัง", "ควรเฝ้าระวัง"
        message = "พบความไม่สมมาตรบางส่วน ลองถ่ายซ้ำในแสงสว่างและท่ายืนตรงเพื่อเปรียบเทียบ"
    else:
        level, title = "ปกติ", "ยังไม่พบความผิดปกติชัดเจน"
        message = "จากภาพนี้ยังไม่พบความไม่สมมาตรชัดเจน ผลนี้ไม่ใช่การวินิจฉัยโรค"

    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = frame.shape[:2]

    def pixel(point):
        return int(point.x * width), int(point.y * height)

    shoulder_left, shoulder_right = pixel(required[11]), pixel(required[12])
    hip_left, hip_right = pixel(required[23]), pixel(required[24])
    shoulder_mid = ((shoulder_left[0] + shoulder_right[0]) // 2, (shoulder_left[1] + shoulder_right[1]) // 2)
    hip_mid = ((hip_left[0] + hip_right[0]) // 2, (hip_left[1] + hip_right[1]) // 2)
    shoulder_color, hip_color = (20, 125, 104), (0, 165, 255)
    for point in (shoulder_left, shoulder_right):
        cv2.circle(frame, point, 10, shoulder_color, -1)
    for point in (hip_left, hip_right):
        cv2.circle(frame, point, 10, hip_color, -1)
    cv2.line(frame, shoulder_left, shoulder_right, shoulder_color, 5)
    cv2.line(frame, hip_left, hip_right, hip_color, 5)
    cv2.line(frame, shoulder_mid, hip_mid, (180, 50, 180), 4)
    cv2.line(frame, shoulder_left, hip_left, (255, 180, 0), 2)
    cv2.line(frame, shoulder_right, hip_right, (255, 180, 0), 2)

    return {
        "level": level, "title": title, "message": message,
        "shoulder": shoulder, "hip": hip, "angle": angle, "shift": shift,
    }, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def show_result(result: dict[str, float | str]) -> None:
    level = str(result["level"])
    status_class = {"เสี่ยงสูง": "danger", "เฝ้าระวัง": "warning", "ปกติ": "success"}.get(level, "success")
    icon = {"danger": "!", "warning": "i", "success": "OK"}[status_class]
    st.markdown(
        f'<div class="result-card {status_class}"><div class="result-kicker">ผลการคัดกรองเบื้องต้น</div>'
        f'<div class="result-title">{icon} {result["title"]}</div><div class="result-message">{result["message"]}</div></div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    metrics = [("ไหล่ต่างระดับ", f"{float(result['shoulder']):.1f}%"), ("สะโพกต่างระดับ", f"{float(result['hip']):.1f}%"), ("มุมเอียงสูงสุด", f"{float(result['angle']):.1f}°"), ("ลำตัวเยื้อง", f"{float(result['shift']):.1f}%")]
    for column, (label, value) in zip(cols, metrics):
        with column:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Prompt:wght@400;500;600;700&display=swap');
        :root { --ink:#17324d; --muted:#64748b; --teal:#0f766e; }
        html, body, [class*="css"] { font-family:'Prompt', sans-serif; }
        .stApp { background:linear-gradient(135deg,#f6fbfb 0%,#f8fafc 52%,#eef8f5 100%); }
        [data-testid="stHeader"] { background:transparent; }
        [data-testid="stSidebar"] { background:#113b4a; }
        [data-testid="stSidebar"] * { color:#ecfeff !important; }
        [data-testid="stSidebar"] hr { border-color:rgba(236,254,255,.18); }
        .block-container { max-width:1280px; padding-top:2.2rem; padding-bottom:3rem; }
        .stApp h1,.stApp h2,.stApp h3,.stApp h4 { color:#17324d !important; opacity:1 !important; letter-spacing:-.02em; }
        .stApp h1 { font-size:clamp(2rem,4vw,3.25rem) !important; font-weight:700 !important; }
        .stApp h2,.stApp h3 { font-weight:700 !important; }
        .stApp p,.stApp label,.stApp [data-testid="stCaptionContainer"] { color:#475569 !important; opacity:1 !important; }
        .hero-subtitle { color:#475569 !important; font-size:1rem; margin-top:-.6rem; }
        .notice { background:#e7f5f3; border:1px solid #b9e3dd; color:#155e59; padding:1rem 1.2rem; border-radius:16px; margin:1.2rem 0 1.6rem; }
        .section-card { background:rgba(255,255,255,.82); border:1px solid #dbe8e7; border-radius:22px; padding:1.25rem; box-shadow:0 12px 35px rgba(26,71,73,.07); min-height:150px; }
        .section-label { color:#0f766e !important; font-size:.8rem; font-weight:700; text-transform:uppercase; letter-spacing:.08em; }
        .empty-state { text-align:center; padding:4rem 1rem; color:#475569 !important; background:#f8fbfb; border:1px dashed #8fbdb8; border-radius:18px; }
        .result-card { padding:1.25rem 1.4rem; border-radius:18px; margin:.35rem 0 1rem; border:1px solid; }
        .result-card.success { background:#ecfdf5; border-color:#a7f3d0; color:#166534; }
        .result-card.warning { background:#fffbeb; border-color:#fde68a; color:#92400e; }
        .result-card.danger { background:#fff1f2; border-color:#fecdd3; color:#9f1239; }
        .result-kicker,.metric-label { font-size:.78rem; font-weight:600; opacity:.72; }
        .result-title { font-size:1.35rem; font-weight:700; margin:.25rem 0; }
        .result-message { font-size:.92rem; line-height:1.7; }
        .metric-card { background:white; border:1px solid #dbe8e7; border-radius:15px; padding:.85rem; min-height:78px; color:#000000 !important; }
        .metric-card .metric-label,.metric-card .metric-value { color:#000000 !important; opacity:1 !important; }
        .metric-value { font-size:1.45rem; font-weight:700; margin-top:.25rem; }
        div.stButton > button { border-radius:12px; min-height:2.8rem; font-weight:600; }
        div.stButton > button[kind="primary"] { background:#0f766e; border-color:#0f766e; }
        div.stButton > button[kind="primary"], div.stButton > button[kind="primary"] p { color:#ffffff !important; }
        div.stButton > button[kind="primary"]:hover { background:#115e59; border-color:#115e59; }
        [data-testid="stFileUploader"] { background:#f8fbfb; border:1px dashed #9bc4c0; border-radius:14px; padding:.35rem; }
        </style>
        """, unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="ระบบคัดกรองกระดูกสันหลัง", page_icon="", layout="wide")
    inject_styles()
    st.markdown("# ระบบคัดกรองกระดูกสันหลังเบื้องต้น")
    st.markdown('<div class="hero-subtitle">Scoliosis Screening · Computer Vision & MediaPipe</div>', unsafe_allow_html=True)
    st.markdown('<div class="notice"><strong>หมายเหตุสำคัญ:</strong> ระบบนี้ใช้สำหรับคัดกรองเบื้องต้นเท่านั้น ไม่ใช่เครื่องมือวินิจฉัยโรค</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## วิธีใช้งาน")
        st.markdown("1. อนุญาตการใช้กล้องเว็บ\n2. ยืนตรงและถ่ายให้เห็นลำตัวเต็มตัว\n3. ตรวจสอบภาพแล้วกดวิเคราะห์\n4. อ่านผลและคำแนะนำ")
        st.divider()
        st.caption("พัฒนาด้วย Python · Streamlit · MediaPipe Pose · OpenCV")

    left, right = st.columns([1.08, .92], gap="large")
    with left:
        st.markdown('<div class="section-label">ขั้นตอนที่ 1</div>', unsafe_allow_html=True)
        st.subheader("ถ่ายภาพหรืออัปโหลดภาพ")
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        camera_enabled = st.session_state.get("camera_enabled", False)
        if camera_enabled:
            camera_image = st.camera_input("กดปุ่มกล้องเพื่อถ่ายภาพ", key="camera_input")
            if st.button("ปิดกล้อง", key="close_camera", width="stretch"):
                st.session_state["camera_enabled"] = False
                st.rerun()
        else:
            camera_image = None
            if st.button("เปิดกล้อง", key="open_camera", type="primary", width="stretch"):
                st.session_state["camera_enabled"] = True
                st.rerun()
            st.caption("กล้องจะเปิดเมื่อคุณกดปุ่มเท่านั้น")
        uploaded_image = st.file_uploader("หรือเลือกภาพด้านหลังจากเครื่อง", type=["jpg", "jpeg", "png", "bmp", "webp"])
        st.markdown('</div>', unsafe_allow_html=True)

        selected_image = camera_image or uploaded_image
        if selected_image is not None:
            st.session_state["image_bytes"] = selected_image.getvalue()
            st.session_state["image_name"] = getattr(selected_image, "name", "camera_photo.jpg")
        if st.session_state.get("image_bytes"):
            image = Image.open(io.BytesIO(st.session_state["image_bytes"])).convert("RGB")
            st.image(image, caption=st.session_state.get("image_name", "ภาพที่เลือก"), width="stretch")
            analyze, clear = st.columns(2)
            with analyze:
                analyze_clicked = st.button("วิเคราะห์ภาพ", type="primary", width="stretch")
            with clear:
                clear_clicked = st.button("ล้างภาพ", width="stretch")
            if clear_clicked:
                for key in ("image_bytes", "image_name", "result", "annotated"):
                    st.session_state.pop(key, None)
                st.rerun()
            if analyze_clicked:
                try:
                    with st.spinner("กำลังวิเคราะห์ภาพด้วย MediaPipe Pose..."):
                        result, annotated = analyze_image(st.session_state["image_bytes"])
                    st.session_state["result"] = result
                    st.session_state["annotated"] = annotated
                except Exception as error:  # noqa: BLE001 - displayed in the UI
                    st.error(str(error))

    with right:
        st.markdown('<div class="section-label">ขั้นตอนที่ 2</div>', unsafe_allow_html=True)
        st.subheader("ผลการคัดกรอง")
        result = st.session_state.get("result")
        if result is None:
            st.markdown('<div class="empty-state"><strong>รอผลการวิเคราะห์</strong><br>ถ่ายภาพหรือเลือกภาพ แล้วกด “วิเคราะห์ภาพ”</div>', unsafe_allow_html=True)
        else:
            show_result(result)
            st.image(st.session_state["annotated"], caption="ภาพพร้อมจุดวัดจาก MediaPipe Pose", width="stretch")


if __name__ == "__main__":
    if streamlit_runtime_exists():
        main()
    else:
        print("กรุณาเปิดแอปด้วยคำสั่ง: python -m streamlit run app.py")
