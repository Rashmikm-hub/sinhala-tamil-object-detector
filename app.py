import streamlit as st
from labels import UI_TEXT
from processor import analyze_image

st.set_page_config(
    page_title="වස්තු ගණනය / பொருள் எண்ணிக்கை",
    layout="wide",
)

# Force readable white text everywhere on a sleek dark-slate/teal gradient background
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0f766e 0%, #0f172a 45%, #020617 100%) !important;
        color: #f8fafc !important;
    }
    .stApp header {
        background: transparent !important;
    }
    /* Force all Streamlit widget labels, radio text, captions, and headings to be bright & legible */
    label, p, span, h1, h2, h3, .stRadio label div, .stRadio label span,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"] {
        color: #f1f5f9 !important;
    }
    .hero {
        background: linear-gradient(125deg, rgba(16, 185, 129, 0.25) 0%, rgba(15, 23, 42, 0.85) 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 20px;
        border: 1px solid rgba(52, 211, 153, 0.45);
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.4);
        margin-bottom: 1.4rem;
    }
    .hero h1 {
        color: #ffffff !important;
        margin: 0 0 0.4rem 0;
        font-size: 2.1rem;
        font-weight: 800;
    }
    .hero p {
        color: #a7f3d0 !important;
        margin: 0;
        font-size: 1.02rem;
    }
    .summary-banner {
        background: rgba(6, 78, 59, 0.78);
        border: 1px solid #10b981;
        border-radius: 12px;
        padding: 0.9rem 1.2rem;
        color: #ecfdf5 !important;
        font-size: 1.05rem;
        font-weight: 600;
        margin: 0.6rem 0 1.2rem 0;
    }
    .kpi-card {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid rgba(52, 211, 153, 0.35);
        border-top: 3px solid #10b981;
        border-radius: 14px;
        padding: 1.1rem;
        text-align: center;
        margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
    }
    .kpi-label {
        color: #cbd5e1 !important;
        font-size: 0.95rem;
    }
    .kpi-value {
        color: #34d399 !important;
        font-size: 2.3rem;
        font-weight: 800;
    }
    .detail-card {
        background: rgba(30, 41, 59, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-left: 5px solid #10b981;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.3);
    }
    .detail-title {
        color: #34d399 !important;
        font-size: 1.2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .pill {
        display: inline-block;
        background: rgba(6, 78, 59, 0.9);
        color: #ecfdf5 !important;
        border: 1px solid rgba(52, 211, 153, 0.5);
        padding: 0.25rem 0.72rem;
        border-radius: 999px;
        font-size: 0.9rem;
        margin: 0.22rem 0.35rem 0.22rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []

top_left, top_right = st.columns([3, 1])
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

    img_col, detail_col = st.columns([1.2, 1])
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