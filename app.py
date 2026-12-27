import base64
import os

import streamlit as st
from labels import UI_TEXT
from processor import analyze_image

st.set_page_config(
    page_title="වස්තු ගණනය / பொருள் எண்ணிக்கை",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def get_background_css():
    """Use local bg.jpg if present; otherwise use a modern indigo dot-grid gradient."""
    for img_name in ("bg.jpg", "bg.png", "bg.webp"):
        if os.path.exists(img_name):
            ext = img_name.split(".")[-1].lower()
            mime = "jpeg" if ext == "jpg" else ext
            with open(img_name, "rb") as f:
                encoded = base64.b64encode(f.read()).decode()
            return f"""
                background-image:
                    linear-gradient(135deg, rgba(10, 12, 28, 0.78) 0%, rgba(15, 23, 42, 0.85) 100%),
                    url("data:image/{mime};base64,{encoded}") !important;
                background-size: cover !important;
                background-position: center !important;
                background-attachment: fixed !important;
            """

    # Default modern dark-indigo + subtle dot-grid background (works 100% offline)
    return """
        background-color: #090d1f !important;
        background-image:
            radial-gradient(rgba(99, 102, 241, 0.22) 1px, transparent 1px),
            radial-gradient(circle at 15% 15%, rgba(99, 102, 241, 0.28) 0%, transparent 45%),
            radial-gradient(circle at 85% 20%, rgba(168, 85, 247, 0.22) 0%, transparent 40%),
            radial-gradient(circle at 50% 90%, rgba(56, 189, 248, 0.16) 0%, transparent 45%) !important;
        background-size: 26px 26px, 100% 100%, 100% 100%, 100% 100% !important;
    """


bg_css = get_background_css()

st.markdown(
    f"""
    <style>
    /* Hide default Streamlit menu/footer clutter and tighten top spacing */
    #MainMenu {{ visibility: hidden; }}
    footer {{ visibility: hidden; }}
    .block-container {{
        padding-top: 1.8rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1200px;
    }}

    .stApp {{
        {bg_css}
        color: #f8fafc !important;
    }}
    .stApp header {{
        background: transparent !important;
    }}

    /* Force crisp readable text on all Streamlit widgets */
    label, p, span, h1, h2, h3, .stRadio label div, .stRadio label span,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"] {{
        color: #f1f5f9 !important;
    }}

    /* Hero banner */
    .hero {{
        background: linear-gradient(135deg, rgba(79, 70, 229, 0.35) 0%, rgba(15, 23, 42, 0.9) 100%);
        padding: 2rem 2.4rem;
        border-radius: 22px;
        border: 1px solid rgba(129, 140, 248, 0.45);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.45);
        margin-bottom: 1.5rem;
    }}
    .hero h1 {{
        color: #ffffff !important;
        margin: 0 0 0.45rem 0;
        font-size: 2.2rem;
        font-weight: 800;
    }}
    .hero p {{
        color: #c7d2fe !important;
        margin: 0;
        font-size: 1.02rem;
    }}

    /* Styled file uploader container */
    [data-testid="stFileUploader"] section {{
        background: rgba(15, 23, 42, 0.85) !important;
        border: 1.5px dashed rgba(129, 140, 248, 0.55) !important;
        border-radius: 16px !important;
        padding: 1.2rem !important;
    }}
    [data-testid="stFileUploader"] section:hover {{
        border-color: #818cf8 !important;
        background: rgba(79, 70, 229, 0.14) !important;
    }}
    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] span {{
        color: #e2e8f0 !important;
    }}
    [data-testid="stFileUploader"] button {{
        background: #4f46e5 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }}

    /* Summary banner */
    .summary-banner {{
        background: linear-gradient(90deg, rgba(67, 56, 202, 0.82) 0%, rgba(15, 23, 42, 0.88) 100%);
        border: 1px solid rgba(129, 140, 248, 0.5);
        border-radius: 14px;
        padding: 0.95rem 1.3rem;
        color: #eef2ff !important;
        font-size: 1.06rem;
        font-weight: 600;
        margin: 0.5rem 0 1.3rem 0;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.28);
    }}

    /* KPI stat cards */
    .kpi-card {{
        background: rgba(15, 23, 42, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-top: 3px solid #6366f1;
        border-radius: 16px;
        padding: 1.2rem;
        text-align: center;
        margin-bottom: 1rem;
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.35);
    }}
    .kpi-label {{
        color: #cbd5e1 !important;
        font-size: 0.92rem;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }}
    .kpi-value {{
        color: #818cf8 !important;
        font-size: 2.5rem;
        font-weight: 800;
        line-height: 1.1;
    }}

    /* Rounded image frame */
    [data-testid="stImage"] img {{
        border-radius: 16px !important;
        border: 1px solid rgba(129, 140, 248, 0.4) !important;
        box-shadow: 0 14px 32px rgba(0, 0, 0, 0.45) !important;
    }}

    /* Object detail cards */
    .detail-card {{
        background: rgba(15, 23, 42, 0.92);
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-left: 4px solid #6366f1;
        border-radius: 16px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 0.95rem;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.32);
    }}
    .detail-title {{
        color: #a5b4fc !important;
        font-size: 1.2rem;
        font-weight: 700;
        margin-bottom: 0.6rem;
    }}
    .pill {{
        display: inline-block;
        background: rgba(49, 46, 129, 0.78);
        color: #eef2ff !important;
        border: 1px solid rgba(129, 140, 248, 0.5);
        padding: 0.3rem 0.78rem;
        border-radius: 999px;
        font-size: 0.88rem;
        font-weight: 600;
        margin: 0.22rem 0.38rem 0.22rem 0;
    }}

    /* Mode & language radio pills */
    div[role="radiogroup"] {{
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.26);
        border-radius: 12px;
        padding: 0.45rem 0.8rem;
        display: inline-flex;
        gap: 0.75rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []

top_left, top_right = st.columns([3.2, 1])
with top_right:
    lang_choice = st.radio(
        "සිංහල / தமிழ்",
        options=["si", "ta"],
        format_func=lambda x: "සිංහල" if x == "si" else "தமிழ்",
        horizontal=True,
    )
txt = UI_TEXT[lang_choice]

with top_left:
    st.markdown(
        f"""
        <div class="hero">
            <h1>{txt['title']}</h1>
            <p>{txt['subtitle']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

mode = st.radio(
    txt["input_mode"],
    options=["upload", "camera"],
    format_func=lambda x: txt["mode_upload"] if x == "upload" else txt["mode_camera"],
    horizontal=True,
)

raw_bytes = None
filename = "camera.jpg"

if mode == "upload":
    uploaded = st.file_uploader(txt["upload_prompt"], type=None)
    if uploaded is not None:
        ext = uploaded.name.lower().split(".")[-1]
        if ext not in ("jpg", "jpeg", "png", "webp"):
            st.error(txt["bad_file"])
        else:
            raw_bytes = uploaded.read()
            filename = uploaded.name
else:
    try:
        cam_file = st.camera_input(txt["camera_prompt"])
        if cam_file is not None:
            raw_bytes = cam_file.read()
    except Exception:
        st.error(txt["camera_error"])

if raw_bytes is not None:
    try:
        result, labelled_img, is_exact_dup = analyze_image(
            raw_bytes, filename, lang_choice, st.session_state.history
        )
    except Exception as e:
        st.error(f"{txt['corrupt_file']} ({e})")
        st.stop()

    for w in result["warnings"]:
        st.warning(w)

    k1, k2 = st.columns(2)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{txt['total_label']}</div>
                <div class="kpi-value">{result['total_objects']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{txt['types_label']}</div>
                <div class="kpi-value">{len(result['counts'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if result["total_objects"] == 0:
        st.info(f"{txt['total_label']} : 0 - {txt['no_objects']}")
    else:
        breakdown = ", ".join(f"{k} {v}" for k, v in result["counts"].items())
        st.markdown(
            f"<div class='summary-banner'>{txt['total_label']} : {result['total_objects']}{txt['summary_sep']}{breakdown}</div>",
            unsafe_allow_html=True,
        )

    img_col, detail_col = st.columns([1.2, 1], gap="large")
    with img_col:
        if labelled_img is not None:
            st.image(labelled_img, use_container_width=True)

    with detail_col:
        if result["objects"]:
            st.subheader(txt["details_heading"])
            for obj in result["objects"]:
                obj_color = obj.get("color", "-")
                obj_pos = obj.get("position", "-")
                if "dress_color" in obj:
                    pills = (
                        f"<span class='pill'>{txt['dress_color_label']}: {obj['dress_color']}</span>"
                        f"<span class='pill'>{txt['pattern_label']}: {obj.get('pattern', '-')}</span>"
                        f"<span class='pill'>{txt['hair_color_label']}: {obj.get('hair_color', '-')}</span>"
                        f"<span class='pill'>{txt['glasses_label']}: {obj.get('glasses', '-')}</span>"
                        f"<span class='pill'>{txt['position_label']}: {obj_pos}</span>"
                        f"<span class='pill'>{txt['posture_label']}: {obj.get('posture', '-')}</span>"
                    )
                else:
                    pills = (
                        f"<span class='pill'>{txt['color_label']}: {obj_color}</span>"
                        f"<span class='pill'>{txt['position_label']}: {obj_pos}</span>"
                    )

                st.markdown(
                    f"""
                    <div class="detail-card">
                        <div class="detail-title">{obj['label']} {obj['index']}</div>
                        <div>{pills}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.caption(txt["saved_msg"])