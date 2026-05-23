import streamlit as st
from ultralytics import YOLO
import cv2
import tempfile
import numpy as np
import time
import io
from collections import Counter
from PIL import Image
# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VisionDrive | Vehicle Detection",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)
# ─── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;1,400&family=DM+Mono:wght@400;500&display=swap');

/* ── tokens (LIGHT THEME) ── */
:root {
    --bg:       #f5f6fa;
    --bg2:      #eef0f7;
    --sur:      #ffffff;
    --sur2:     #f0f2f9;
    --bdr:      rgba(0,0,0,0.08);
    --bdr2:     rgba(0,0,0,0.13);
    --txt:      #1a1d2e;
    --muted:    #5a6282;
    --dim:      #9098b8;
    --blue:     #3d5fdb;
    --blue2:    #2d4cc8;
    --teal:     #0aad8f;
    --amber:    #d9920a;
    --rose:     #e8304f;
    --violet:   #7c3fd6;
    --blue-g:   rgba(61,95,219,0.08);
    --teal-g:   rgba(10,173,143,0.08);
    --amber-g:  rgba(217,146,10,0.08);
    --rose-g:   rgba(232,48,79,0.08);
    --violet-g: rgba(124,63,214,0.08);
}

/* ── base ── */
.stApp {
    background: var(--bg);
    background-image:
        radial-gradient(ellipse 90% 55% at 50% -5%,  rgba(61,95,219,.07) 0%, transparent 65%),
        radial-gradient(ellipse 45% 35% at 92% 85%,  rgba(10,173,143,.05) 0%, transparent 55%),
        radial-gradient(ellipse 35% 30% at 5%  75%,  rgba(124,63,214,.04) 0%, transparent 50%);
    font-family: 'DM Sans', sans-serif;
    color: var(--txt);
}

/* ── header ── */
.vd-header { padding:2.2rem 0 1.6rem; text-align:center; }

.vd-eyebrow {
    display:inline-flex; align-items:center; gap:8px;
    background:rgba(61,95,219,.08);
    border:1px solid rgba(61,95,219,.20);
    border-radius:100px; padding:5px 16px;
    font-family:'DM Mono',monospace;
    font-size:.65rem; letter-spacing:.2em; color:var(--blue2);
    margin-bottom:1.1rem;
}
.vd-eyebrow .dot {
    width:6px; height:6px; border-radius:50%;
    background:var(--teal);
    animation:blink 2.4s ease-in-out infinite;
}
@keyframes blink { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.4;transform:scale(.65)} }

/* ── REDUCED TITLE SIZE ── */
.vd-header h1 {
    font-family:'Syne',sans-serif;
    font-size:clamp(1.4rem, 3vw, 2.2rem);
    font-weight:800; letter-spacing:-0.03em;
    color:var(--txt); margin:0 0 .5rem; line-height:1.1;
}
.vd-header h1 mark {
    background:linear-gradient(120deg,var(--blue2) 0%,var(--teal) 100%);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    background-clip:text; padding:0;
}
.vd-sub { font-size:.88rem; color:var(--muted); margin-bottom:1.6rem; }

.vd-chips { display:flex; justify-content:center; gap:7px; flex-wrap:wrap; }
.vd-chip {
    background:var(--sur); border:1px solid var(--bdr2);
    border-radius:8px; padding:5px 13px;
    font-size:.73rem; font-weight:500; color:var(--muted);
    display:flex; align-items:center; gap:5px;
    box-shadow:0 1px 3px rgba(0,0,0,0.06);
}

/* ── divider ── */
.vd-hr { height:1px; background:var(--bdr); margin:1.5rem 0; }

/* ── section label ── */
.slabel {
    font-family:'DM Mono',monospace;
    font-size:.62rem; letter-spacing:.22em; text-transform:uppercase;
    color:var(--dim); margin-bottom:.8rem;
    display:flex; align-items:center; gap:8px;
}
.slabel::after { content:''; flex:1; height:1px; background:var(--bdr); }

/* ── mode radio ── */
div[data-testid="stRadio"] > label { display:none; }
div[data-testid="stRadio"] div[role="radiogroup"] { display:flex; gap:6px; flex-wrap:wrap; }
div[data-testid="stRadio"] label[data-baseweb="radio"] {
    background:var(--sur) !important; border:1px solid var(--bdr2) !important;
    border-radius:10px !important; padding:.5rem 1.15rem !important;
    cursor:pointer; margin:0 !important; transition:all .18s !important;
    box-shadow:0 1px 3px rgba(0,0,0,0.06) !important;
}
div[data-testid="stRadio"] label[data-baseweb="radio"]:hover {
    border-color:var(--blue) !important; background:var(--blue-g) !important;
}
div[data-testid="stRadio"] label[data-baseweb="radio"] p {
    font-family:'DM Sans',sans-serif !important;
    font-size:.86rem !important; font-weight:500 !important;
    color:var(--txt) !important; margin:0 !important;
}

/* ── sidebar ── */
section[data-testid="stSidebar"] {
    background:var(--bg2) !important;
    border-right:1px solid var(--bdr) !important;
}
section[data-testid="stSidebar"] * { font-family:'DM Sans',sans-serif; color:var(--txt) !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    font-family:'Syne',sans-serif !important;
    font-size:.75rem !important; font-weight:700 !important;
    letter-spacing:.1em; text-transform:uppercase; color:var(--muted) !important;
}
section[data-testid="stSidebar"] hr { border-color:var(--bdr) !important; }

/* ── slider ── */
div[data-testid="stSlider"] > div > div > div {
    background:linear-gradient(90deg,var(--blue),var(--teal)) !important;
}

/* ── selectbox ── */
div[data-testid="stSelectbox"] > div > div {
    background:var(--sur) !important; border-color:var(--bdr2) !important;
    color:var(--txt) !important;
}

/* ── primary button ── */
.stButton > button {
    background:var(--blue) !important; border:none !important;
    color:#fff !important; font-family:'DM Sans',sans-serif !important;
    font-size:.82rem !important; font-weight:600 !important;
    border-radius:10px !important; padding:.55rem 1rem !important;
    width:100% !important; letter-spacing:.02em !important;
    box-shadow:0 2px 12px rgba(61,95,219,.25) !important;
    transition:all .18s !important;
}
.stButton > button:hover {
    background:var(--blue2) !important;
    box-shadow:0 4px 20px rgba(61,95,219,.38) !important;
    transform:translateY(-1px) !important;
}

/* ── download button ── */
.stDownloadButton > button {
    background:var(--sur) !important;
    border:1px solid var(--bdr2) !important;
    color:var(--muted) !important;
    font-family:'DM Sans',sans-serif !important;
    font-size:.8rem !important; font-weight:500 !important;
    border-radius:10px !important; padding:.5rem 1rem !important;
    width:100% !important; transition:all .18s !important;
    box-shadow:0 1px 3px rgba(0,0,0,0.06) !important;
}
.stDownloadButton > button:hover {
    border-color:var(--teal) !important;
    color:var(--teal) !important;
    background:var(--teal-g) !important;
}

/* ── file uploader ── */
div[data-testid="stFileUploader"] {
    background:var(--sur); border:1.5px dashed var(--bdr2);
    border-radius:16px; padding:1.25rem; transition:all .2s;
    box-shadow:0 1px 4px rgba(0,0,0,0.06);
}
div[data-testid="stFileUploader"]:hover {
    border-color:var(--blue); background:var(--blue-g);
}
div[data-testid="stFileUploader"] label { color:var(--muted) !important; font-size:.85rem !important; }

/* ── images ── */
div[data-testid="stImage"] img {
    border-radius:12px; border:1px solid var(--bdr2);
    box-shadow:0 2px 8px rgba(0,0,0,0.08);
}

/* ── alerts ── */
div[data-testid="stAlert"] {
    border-radius:12px !important; border:1px solid var(--bdr2) !important;
    border-left:3px solid var(--blue) !important;
    background:var(--sur) !important;
    font-family:'DM Sans',sans-serif !important; color:var(--muted) !important;
    box-shadow:0 1px 4px rgba(0,0,0,0.06) !important;
}

/* ── expander ── */
details {
    background:var(--sur) !important; border:1px solid var(--bdr) !important;
    border-radius:12px !important; padding:.5rem !important; margin-top:.75rem !important;
    box-shadow:0 1px 4px rgba(0,0,0,0.06) !important;
}
details summary { font-family:'DM Sans',sans-serif; font-size:.84rem; font-weight:600; color:var(--muted); }

/* ── progress ── */
div[data-testid="stProgressBar"] > div > div {
    background:linear-gradient(90deg,var(--blue),var(--teal)) !important;
    border-radius:100px !important;
}

/* ── spinner ── */
div[data-testid="stSpinner"] { color:var(--blue) !important; }

/* ── metric cards ── */
.mc {
    background:var(--sur); border:1px solid var(--bdr);
    border-radius:14px; padding:1.1rem 1rem 1rem;
    position:relative; overflow:hidden;
    box-shadow:0 2px 8px rgba(0,0,0,0.07);
}
.mc::before {
    content:''; position:absolute; top:0; left:0; right:0;
    height:2px; border-radius:14px 14px 0 0;
}
.mc.bl::before { background:linear-gradient(90deg,var(--blue),var(--blue2)); }
.mc.tl::before { background:linear-gradient(90deg,var(--teal),#00c9a7); }
.mc.am::before { background:linear-gradient(90deg,var(--amber),#f0a500); }
.mc.vl::before { background:linear-gradient(90deg,var(--violet),#9b5de5); }
.mc-val {
    font-family:'Syne',sans-serif; font-size:2rem; font-weight:800;
    color:var(--txt); line-height:1; margin-bottom:.25rem;
}
.mc-val.bl { color:var(--blue); }
.mc-val.tl { color:var(--teal); }
.mc-val.am { color:var(--amber); }
.mc-val.vl { color:var(--violet); }
.mc-lbl { font-size:.65rem; font-weight:600; letter-spacing:.13em; text-transform:uppercase; color:var(--dim); }
.mc-sub { font-size:.72rem; color:var(--muted); margin-top:.2rem; }

/* ── image labels ── */
.il { font-family:'DM Mono',monospace; font-size:.62rem; letter-spacing:.14em; text-transform:uppercase; margin-bottom:6px; }
.il.o { color:var(--dim); }
.il.d { color:var(--blue); }

/* ── source chip ── */
.sch {
    display:inline-flex; align-items:center; gap:6px;
    background:var(--sur); border:1px solid var(--bdr2);
    border-radius:100px; padding:4px 13px;
    font-family:'DM Mono',monospace; font-size:.6rem; letter-spacing:.07em; color:var(--muted);
    margin-bottom:1rem; box-shadow:0 1px 3px rgba(0,0,0,0.06);
}

/* ── detection item ── */
.di { background:var(--sur2); border:1px solid var(--bdr); border-radius:10px; padding:.72rem .9rem; margin-bottom:.45rem; }
.di-row { display:flex; justify-content:space-between; align-items:center; margin-bottom:.45rem; }
.di-name { font-size:.82rem; font-weight:600; color:var(--txt); display:flex; align-items:center; gap:7px; }
.di-conf { font-family:'DM Mono',monospace; font-size:.7rem; }
.di-bar  { height:3px; background:rgba(0,0,0,.07); border-radius:100px; overflow:hidden; }
.di-fill { height:3px; border-radius:100px; }
.di-bbox { font-family:'DM Mono',monospace; font-size:.58rem; color:var(--dim); margin-top:5px; }
.cls-dot { width:8px; height:8px; border-radius:50%; flex-shrink:0; }

/* ── history items ── */
.hi {
    padding:.5rem .65rem; border-bottom:1px solid var(--bdr);
    font-size:.75rem; display:flex; justify-content:space-between; align-items:center;
}
.hi:last-child { border-bottom:none; }
.hi-name { color:var(--muted); font-weight:500; max-width:120px;
           overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.hi-cnt  { font-family:'DM Mono',monospace; font-size:.68rem; color:var(--blue); }

/* ── class summary ── */
.cls-sum {
    text-align:center; background:var(--sur2);
    border:1px solid var(--bdr); border-radius:10px; padding:.65rem .5rem;
}

/* ── sidebar stats grid ── */
.sb-grid { display:grid; grid-template-columns:1fr 1fr; gap:7px; margin:.5rem 0; }
.sb-stat { background:var(--sur); border:1px solid var(--bdr); border-radius:10px; padding:.6rem .7rem; text-align:center; box-shadow:0 1px 3px rgba(0,0,0,0.05); }
.sb-val  { font-family:'Syne',sans-serif; font-size:1.25rem; font-weight:800; color:var(--blue); line-height:1; }
.sb-lbl  { font-size:.58rem; font-weight:600; letter-spacing:.1em; text-transform:uppercase; color:var(--dim); margin-top:3px; }

/* ── footer ── */
.vd-footer { text-align:center; padding:2rem 1rem; margin-top:1rem; }
.ft-mono { font-family:'DM Mono',monospace; font-size:.6rem; letter-spacing:.22em; text-transform:uppercase; color:var(--dim); margin-bottom:1rem; }
.team-grid { display:flex; justify-content:center; gap:8px; flex-wrap:wrap; }
.tc { background:var(--sur); border:1px solid var(--bdr); border-radius:12px; padding:.75rem 1.25rem; text-align:left; box-shadow:0 2px 6px rgba(0,0,0,0.07); }
.tc-name { font-size:.85rem; font-weight:600; color:var(--txt); }
.tc-id   { font-family:'DM Mono',monospace; font-size:.58rem; color:var(--blue); margin-top:2px; }

/* ── misc overrides ── */
h2,h3 { font-family:'Syne',sans-serif !important; color:var(--txt) !important; font-size:1rem !important; }
label  { color:var(--muted) !important; }
p      { color:var(--txt) !important; }
hr     { border-color:var(--bdr) !important; }

/* ── Streamlit base overrides for light theme ── */
.stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
}
[data-testid="stHeader"] {
    background-color: var(--bg) !important;
    border-bottom: 1px solid var(--bdr) !important;
}
[data-testid="stToolbar"] { background-color: var(--bg) !important; }
.main .block-container { background-color: transparent !important; }
</style>
""", unsafe_allow_html=True)


# ─── CONSTANTS ───────────────────────────────────────────────────────────────
CLS_CFG = {
    "car":        {"color": "#3d5fdb", "emoji": "🚗"},
    "motorcycle": {"color": "#e8304f", "emoji": "🏍️"},
    "bus":        {"color": "#d9920a", "emoji": "🚌"},
    "truck":      {"color": "#7c3fd6", "emoji": "🚛"},
}
DEFAULT_CFG = {"color": "#0aad8f", "emoji": "🔍"}


# ─── HELPERS ─────────────────────────────────────────────────────────────────
def resize_for_inference(img: np.ndarray, max_dim: int) -> np.ndarray:
    """Downscale large images before inference — speeds up processing significantly."""
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    scale = max_dim / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def bgr_to_png_bytes(img: np.ndarray) -> bytes:
    """Convert a BGR numpy image to PNG bytes for download."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


def push_history(name: str, count: int, ms: float):
    st.session_state.history.insert(0, {"name": name, "count": count, "ms": ms})
    st.session_state.history = st.session_state.history[:12]
    st.session_state.images_processed += 1
    st.session_state.total_detections += count


# ─── SESSION STATE ────────────────────────────────────────────────────────────
for k, v in [("total_detections", 0), ("images_processed", 0), ("history", [])]:
    if k not in st.session_state:
        st.session_state[k] = v


# ─── MODEL ───────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading YOLOv8 model…")
def load_model():
    return YOLO(r"C:\Users\ASUS\runs\detect\train3\weights\best.pt")

model = load_model()


# ─── HEADER ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="vd-header">
    <div class="vd-eyebrow"><span class="dot"></span>VRSU · YOLOv8 · TEAM 11</div>
    <h1> <mark>Vehicle Detection</mark> &amp; Road Scene Annotation</h1>
    <div class="vd-sub">Upload traffic images or video to automatically detect and annotate Cars, Motorcycles, Buses &amp; Trucks using YOLOv8</div>
    <div class="vd-chips">
        <div class="vd-chip">⚡ YOLOv8</div>
        <div class="vd-chip">🎯 4 Classes</div>
        <div class="vd-chip">📷 Image · Video · Webcam</div>
        <div class="vd-chip">💾 Annotated Export</div>
        <div class="vd-chip">📊 Per-run Analytics</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Detection Controls")
    st.markdown("---")

    confidence = st.slider(
        "🎯 Confidence Threshold", 0.10, 1.00, 0.50, step=0.05,
        help="Detections below this score are suppressed",
    )
    video_skip = st.selectbox(
        "⏩ Video Frame Skip",
        options=[1, 2, 3, 5], index=1,
        format_func=lambda x: f"Every {x} frame{'s' if x > 1 else ''}",
        help="Skip frames for faster video processing.",
    )
    infer_size = st.selectbox(
        "📐 Max Inference Size",
        options=[640, 960, 1280], index=2,
        format_func=lambda x: f"{x} px",
        help="Images larger than this are scaled down before inference.",
    )

    st.markdown("---")
    st.markdown("### 🚦 Class Legend")
    st.markdown("""
    <div style="font-family:'DM Sans',sans-serif;font-size:.82rem;line-height:2.6;">
        <div style="display:flex;align-items:center;gap:9px;">
            <span style="width:9px;height:9px;border-radius:50%;background:#3d5fdb;display:inline-block;flex-shrink:0"></span>
            <span style="color:#5a6282">Car</span>
        </div>
        <div style="display:flex;align-items:center;gap:9px;">
            <span style="width:9px;height:9px;border-radius:50%;background:#e8304f;display:inline-block;flex-shrink:0"></span>
            <span style="color:#5a6282">Motorcycle</span>
        </div>
        <div style="display:flex;align-items:center;gap:9px;">
            <span style="width:9px;height:9px;border-radius:50%;background:#d9920a;display:inline-block;flex-shrink:0"></span>
            <span style="color:#5a6282">Bus</span>
        </div>
        <div style="display:flex;align-items:center;gap:9px;">
            <span style="width:9px;height:9px;border-radius:50%;background:#7c3fd6;display:inline-block;flex-shrink:0"></span>
            <span style="color:#5a6282">Truck</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📊 Session Stats")
    st.markdown(f"""
    <div class="sb-grid">
        <div class="sb-stat">
            <div class="sb-val">{st.session_state.images_processed}</div>
            <div class="sb-lbl">Runs</div>
        </div>
        <div class="sb-stat">
            <div class="sb-val">{st.session_state.total_detections}</div>
            <div class="sb-lbl">Detected</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── detection history log ──
    if st.session_state.history:
        st.markdown("---")
        st.markdown("### 🕓 Recent Runs")
        rows = "".join(
            f'<div class="hi">'
            f'<span class="hi-name" title="{h["name"]}">{h["name"]}</span>'
            f'<span class="hi-cnt">{h["count"]} det · {h["ms"]:.0f}ms</span>'
            f'</div>'
            for h in st.session_state.history
        )
        st.markdown(
            f'<div style="background:var(--sur);border:1px solid var(--bdr);'
            f'border-radius:12px;overflow:hidden;box-shadow:0 1px 4px rgba(0,0,0,0.07)">{rows}</div>',
            unsafe_allow_html=True,
        )
        if st.button("🗑 Clear History"):
            st.session_state.history = []
            st.session_state.images_processed = 0
            st.session_state.total_detections = 0
            st.rerun()


# ─── MODE SELECTOR ───────────────────────────────────────────────────────────
st.markdown('<div class="slabel">Select Input Mode</div>', unsafe_allow_html=True)
option = st.radio(
    "Input Mode",
    ("🖼️  Image", "🎥  Video", "📷  Webcam"),
    horizontal=True,
    label_visibility="collapsed",
)
st.markdown('<div class="vd-hr"></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# IMAGE MODE
# ════════════════════════════════════════════════════════════════════════════
if "Image" in option:

    st.markdown('<div class="slabel">Upload Image</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Drop an image here — JPG, PNG or JPEG",
        type=["jpg", "jpeg", "png"],
        label_visibility="visible",
    )
    st.markdown('<div class="vd-hr"></div>', unsafe_allow_html=True)

    if uploaded is not None:
        raw    = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        img_orig = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        h0, w0 = img_orig.shape[:2]

        # ── performance: scale down before inference ──
        img_infer = resize_for_inference(img_orig, max_dim=infer_size)

        st.markdown(
            f"<div class='sch'>📁 &nbsp;{uploaded.name}"
            f"&nbsp;·&nbsp;{w0}×{h0} px"
            f"&nbsp;·&nbsp;{uploaded.size // 1024} KB</div>",
            unsafe_allow_html=True,
        )

        col_o, col_d = st.columns(2, gap="medium")
        with col_o:
            st.markdown("<div class='il o'>◈ Original</div>", unsafe_allow_html=True)
            st.image(img_orig, channels="BGR", use_container_width=True)

        # ── run inference ──
        t0 = time.perf_counter()
        with st.spinner("Running YOLOv8 inference…"):
            results    = model(img_infer, conf=confidence, verbose=False)
            annotated  = results[0].plot()
            detections = results[0].boxes
            n_det      = len(detections) if detections is not None else 0
        inf_ms = (time.perf_counter() - t0) * 1000

        # scale annotation back to original resolution for clean display
        if img_infer.shape[:2] != img_orig.shape[:2]:
            annotated = cv2.resize(annotated, (w0, h0), interpolation=cv2.INTER_LINEAR)

        with col_d:
            st.markdown("<div class='il d'>◈ Detected</div>", unsafe_allow_html=True)
            st.image(annotated, channels="BGR", use_container_width=True)

        push_history(uploaded.name, n_det, inf_ms)

        # ── download annotated result ──
        st.download_button(
            label="⬇  Download Annotated Image",
            data=bgr_to_png_bytes(annotated),
            file_name=f"detected_{uploaded.name.rsplit('.', 1)[0]}.png",
            mime="image/png",
        )

        # ── metrics row ──
        st.markdown('<div class="vd-hr"></div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""<div class="mc bl">
                <div class="mc-val bl">{n_det}</div>
                <div class="mc-lbl">Vehicles Found</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""<div class="mc tl">
                <div class="mc-val tl">{inf_ms:.0f}<span style="font-size:1rem">ms</span></div>
                <div class="mc-lbl">Inference Time</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            st.markdown(f"""<div class="mc am">
                <div class="mc-val am">{confidence*100:.0f}<span style="font-size:1rem">%</span></div>
                <div class="mc-lbl">Confidence Thr.</div>
            </div>""", unsafe_allow_html=True)
        with m4:
            st.markdown(f"""<div class="mc vl">
                <div class="mc-val vl" style="font-size:1.25rem">{w0}×{h0}</div>
                <div class="mc-lbl">Resolution</div>
                <div class="mc-sub">inferred @ {infer_size}px</div>
            </div>""", unsafe_allow_html=True)

        # ── detection breakdown ──
        if detections is not None and n_det > 0:
            with st.expander("📋 Detection Breakdown", expanded=True):

                # class summary tiles
                cls_counts = Counter(
                    model.names.get(int(b.cls[0]), f"cls_{int(b.cls[0])}").lower()
                    for b in detections
                )
                scols = st.columns(max(len(cls_counts), 1))
                for i, (cls, cnt) in enumerate(cls_counts.items()):
                    cfg = CLS_CFG.get(cls, DEFAULT_CFG)
                    with scols[i]:
                        st.markdown(f"""
                        <div class="cls-sum" style="border-color:{cfg['color']}35">
                            <div style="font-size:1.5rem;margin-bottom:2px">{cfg['emoji']}</div>
                            <div style="font-family:'Syne',sans-serif;font-size:1.5rem;
                                        font-weight:800;color:{cfg['color']};line-height:1">{cnt}</div>
                            <div style="font-size:.6rem;font-weight:600;letter-spacing:.1em;
                                        text-transform:uppercase;color:var(--dim)">{cls}</div>
                        </div>""", unsafe_allow_html=True)

                st.markdown("<div style='height:1px;background:var(--bdr);margin:.85rem 0'></div>",
                            unsafe_allow_html=True)

                # ── confidence distribution bar chart (pure CSS) ──
                all_confs = [float(b.conf[0]) * 100 for b in detections]
                buckets   = [0] * 5
                for c in all_confs:
                    buckets[min(int(c // 20), 4)] += 1
                b_max   = max(buckets) or 1
                b_lbls  = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]

                bars = "".join(
                    f"""<div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:4px">
                            <div style="font-family:'DM Mono',monospace;font-size:.6rem;
                                        color:var(--muted)">{v if v else ''}</div>
                            <div style="width:100%;background:var(--sur2);border-radius:6px;
                                        height:72px;display:flex;align-items:flex-end;overflow:hidden;
                                        border:1px solid var(--bdr)">
                                <div style="width:100%;height:{int(v/b_max*100)}%;
                                            background:linear-gradient(180deg,var(--blue),var(--teal));
                                            border-radius:4px"></div>
                            </div>
                            <div style="font-family:'DM Mono',monospace;font-size:.55rem;
                                        color:var(--dim);text-align:center">{lbl}</div>
                        </div>"""
                    for v, lbl in zip(buckets, b_lbls)
                )
                st.markdown(
                    f'<div class="slabel" style="margin-bottom:.6rem">Confidence Distribution</div>'
                    f'<div style="display:flex;gap:6px;align-items:flex-end;padding:0 .25rem;margin-bottom:.85rem">{bars}</div>',
                    unsafe_allow_html=True,
                )

                st.markdown("<div style='height:1px;background:var(--bdr);margin:.85rem 0'></div>",
                            unsafe_allow_html=True)

                # per-detection list
                for idx, box in enumerate(detections):
                    conf_val = float(box.conf[0]) * 100
                    cls_id   = int(box.cls[0])
                    cls_name = model.names.get(cls_id, f"cls_{cls_id}").lower()
                    cfg      = CLS_CFG.get(cls_name, DEFAULT_CFG)
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

                    st.markdown(f"""
                    <div class="di">
                        <div class="di-row">
                            <span class="di-name">
                                <span class="cls-dot" style="background:{cfg['color']}"></span>
                                #{idx+1} &nbsp;{cfg['emoji']} {cls_name.upper()}
                            </span>
                            <span class="di-conf" style="color:{cfg['color']}">{conf_val:.1f}%</span>
                        </div>
                        <div class="di-bar">
                            <div class="di-fill" style="width:{int(conf_val)}%;
                                 background:linear-gradient(90deg,{cfg['color']},{cfg['color']}88)"></div>
                        </div>
                        <div class="di-bbox">
                            ({x1},{y1}) → ({x2},{y2}) &nbsp;·&nbsp; {x2-x1}×{y2-y1} px
                        </div>
                    </div>""", unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style="text-align:center;padding:4.5rem 1rem;
                    border:1.5px dashed rgba(0,0,0,0.10);border-radius:20px;
                    background:rgba(255,255,255,0.7);margin-top:.5rem;
                    box-shadow:0 2px 12px rgba(0,0,0,0.06);">
            <div style="font-size:2.8rem;letter-spacing:.35em;margin-bottom:1rem;">🚗 🏍️ 🚌 🚛</div>
            <div style="font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:700;
                        color:#1a1d2e;margin-bottom:.5rem;">Ready to Detect</div>
            <div style="font-family:'DM Sans',sans-serif;font-size:.85rem;color:#5a6282;
                        max-width:320px;margin:0 auto;line-height:1.7;">
                Upload a traffic or road scene above.<br>
                Annotated results can be downloaded as PNG.
            </div>
        </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# VIDEO MODE
# ════════════════════════════════════════════════════════════════════════════
elif "Video" in option:
    st.markdown('<div class="slabel">Video Analysis</div>', unsafe_allow_html=True)
    st.info("Upload a video to run frame-by-frame vehicle detection. Tune Frame Skip and Inference Size in the sidebar for speed.")

    uploaded = st.file_uploader("Drop video here", type=["mp4", "avi", "mov"])

    if uploaded is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded.read())
        tfile.flush()

        cap          = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_native   = cap.get(cv2.CAP_PROP_FPS) or 30

        col_vid, col_stats = st.columns([3, 1], gap="large")
        with col_vid:
            stframe = st.empty()
        with col_stats:
            st.markdown(f"""
            <div class="mc bl" style="margin-bottom:.7rem">
                <div class="mc-val bl">{total_frames}</div>
                <div class="mc-lbl">Total Frames</div>
            </div>
            <div class="mc tl" style="margin-bottom:.7rem">
                <div class="mc-val tl">{fps_native:.0f}</div>
                <div class="mc-lbl">Native FPS</div>
            </div>""", unsafe_allow_html=True)
            live_slot = st.empty()

        progress  = st.progress(0, text="Initializing…")
        frame_idx = processed = peak_det = total_det = 0
        t_start   = time.perf_counter()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            # performance: skip frames
            if frame_idx % video_skip != 0:
                continue

            infer_f = resize_for_inference(frame, max_dim=infer_size)
            res     = model(infer_f, conf=confidence, verbose=False)
            ann     = res[0].plot()

            if infer_f.shape[:2] != frame.shape[:2]:
                ann = cv2.resize(ann, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)

            n     = len(res[0].boxes) if res[0].boxes is not None else 0
            total_det += n
            peak_det   = max(peak_det, n)
            processed += 1

            stframe.image(ann, channels="BGR", use_container_width=True)
            live_slot.markdown(f"""
            <div class="mc am">
                <div class="mc-val am">{n}</div>
                <div class="mc-lbl">This Frame</div>
            </div>""", unsafe_allow_html=True)

            if total_frames > 0:
                progress.progress(
                    min(frame_idx / total_frames, 1.0),
                    text=f"Frame {frame_idx} / {total_frames} · {n} detected",
                )

        elapsed = time.perf_counter() - t_start
        cap.release()
        progress.progress(1.0, text="Done ✅")
        st.success("✅ Video processing complete!")

        # ── video summary metrics ──
        st.markdown('<div class="vd-hr"></div>', unsafe_allow_html=True)
        st.markdown('<div class="slabel">Video Summary</div>', unsafe_allow_html=True)
        vs1, vs2, vs3, vs4 = st.columns(4)
        with vs1:
            st.markdown(f"""<div class="mc bl">
                <div class="mc-val bl">{total_det}</div>
                <div class="mc-lbl">Total Detections</div>
            </div>""", unsafe_allow_html=True)
        with vs2:
            st.markdown(f"""<div class="mc tl">
                <div class="mc-val tl">{peak_det}</div>
                <div class="mc-lbl">Peak / Frame</div>
            </div>""", unsafe_allow_html=True)
        with vs3:
            avg = total_det / processed if processed else 0
            st.markdown(f"""<div class="mc am">
                <div class="mc-val am">{avg:.1f}</div>
                <div class="mc-lbl">Avg / Frame</div>
            </div>""", unsafe_allow_html=True)
        with vs4:
            st.markdown(f"""<div class="mc vl">
                <div class="mc-val vl">{elapsed:.1f}<span style="font-size:1rem">s</span></div>
                <div class="mc-lbl">Total Time</div>
            </div>""", unsafe_allow_html=True)

        push_history(uploaded.name, total_det, elapsed * 1000)


# ════════════════════════════════════════════════════════════════════════════
# WEBCAM MODE
# ════════════════════════════════════════════════════════════════════════════
elif "Webcam" in option:
    st.markdown('<div class="slabel">Live Feed Detection</div>', unsafe_allow_html=True)
    st.warning("Webcam requires a local environment with camera permissions granted.")

    c1, _ = st.columns([1, 3])
    with c1:
        run = st.checkbox("🟢 Activate Feed")

    frame_window = st.empty()
    live_det     = st.empty()

    if run:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("❌ Cannot access webcam. Check permissions or device connection.")
        else:
            fidx = 0
            while run:
                ret, frame = cap.read()
                if not ret:
                    st.error("❌ Frame capture failed.")
                    break
                fidx += 1
                if fidx % video_skip != 0:
                    continue
                infer_f = resize_for_inference(frame, max_dim=infer_size)
                res     = model(infer_f, conf=confidence, verbose=False)
                ann     = res[0].plot()
                if infer_f.shape[:2] != frame.shape[:2]:
                    ann = cv2.resize(ann, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
                n = len(res[0].boxes) if res[0].boxes is not None else 0
                frame_window.image(ann, channels="BGR", use_container_width=True)
                live_det.markdown(f"""
                <div class="mc am" style="max-width:180px">
                    <div class="mc-val am">{n}</div>
                    <div class="mc-lbl">Live Detections</div>
                </div>""", unsafe_allow_html=True)
            cap.release()
    else:
        st.markdown("""
        <div style="text-align:center;padding:3.5rem;
                    border:1.5px dashed rgba(0,0,0,0.10);
                    border-radius:20px;background:rgba(255,255,255,0.7);
                    box-shadow:0 2px 12px rgba(0,0,0,0.06);">
            <div style="font-size:3rem;margin-bottom:1rem">📷</div>
            <div style="font-family:'Syne',sans-serif;font-size:1rem;
                        font-weight:700;color:#1a1d2e;margin-bottom:.4rem">Camera Ready</div>
            <div style="font-family:'DM Sans',sans-serif;font-size:.82rem;color:#5a6282">
                Toggle the checkbox above to begin live detection
            </div>
        </div>""", unsafe_allow_html=True)


# ─── FOOTER ──────────────────────────────────────────────────────────────────
st.markdown('<div class="vd-hr" style="margin-top:3rem"></div>', unsafe_allow_html=True)
st.markdown("""
<div class="vd-footer">
    <div class="ft-mono">⚡ VisionDrive · YOLOv8 + Streamlit · Team 11</div>
    <div class="team-grid">
        <div class="tc">
            <div class="tc-name">Vadlamudi Rajanandini</div>
            <div class="tc-id">2300032095</div>
        </div>
        <div class="tc">
            <div class="tc-name">Vempa Tanvi Sri</div>
            <div class="tc-id">2300090289</div>
        </div>
        <div class="tc">
            <div class="tc-name">Bandla Sandhya</div>
            <div class="tc-id">2300032243</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)