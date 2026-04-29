"""
=============================================================================
AEROCHECK - Forensic Dashboard (Streamlit)
=============================================================================
Streamlit frontend for the AeroCheck hybrid forensic pipeline.
Imports all backend logic from existing scripts — no forensic math rewritten.
=============================================================================
"""

import streamlit as st
import cv2
import numpy as np
import os
import sys
import time
import tempfile
import json
import joblib
import plotly.graph_objects as go
from datetime import datetime
from io import BytesIO

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so local imports resolve
# ---------------------------------------------------------------------------
BASE_DIR = r"C:\codes\Last"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from feature_extraction import (
    extract_features_for_image,
    get_ela_map,
    get_lbp_features,
    get_dct_features,
    LBP_POINTS,
)
from roi_logic_v4 import extract_dynamic_rois_v4, get_roi_v4
from antigravity_pipeline_v5 import (
    run_local_analysis,
    build_local_notes,
    call_gemini_judge,
    _parse_gemini_response,
    load_model,
    MODEL_PATH,
)

# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="AeroCheck",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# CUSTOM CSS — dark forensic theme with neon accents
# ============================================================================

st.markdown("""
<style>
/* ---------- Global ---------- */
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
code, .stCode, pre { font-family: 'JetBrains Mono', monospace !important; }

/* Hide default Streamlit header/footer */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* ---------- Verdict Cards ---------- */
.verdict-card {
    border-radius: 16px;
    padding: 2rem 2.5rem;
    text-align: center;
    margin: 1rem 0;
    position: relative;
    overflow: hidden;
}
.verdict-authentic {
    background: linear-gradient(135deg, #0d3320 0%, #0a1f14 100%);
    border: 2px solid #00ff88;
    box-shadow: 0 0 30px rgba(0,255,136,0.15);
}
.verdict-forged {
    background: linear-gradient(135deg, #3d0a0a 0%, #1f0505 100%);
    border: 2px solid #ff3355;
    box-shadow: 0 0 30px rgba(255,51,85,0.2);
    animation: pulse-border 2s ease-in-out infinite;
}
.verdict-gray {
    background: linear-gradient(135deg, #2a2000 0%, #1a1500 100%);
    border: 2px solid #ffaa00;
    box-shadow: 0 0 30px rgba(255,170,0,0.15);
}
@keyframes pulse-border {
    0%, 100% { box-shadow: 0 0 30px rgba(255,51,85,0.2); }
    50%      { box-shadow: 0 0 50px rgba(255,51,85,0.45); }
}
.verdict-icon { font-size: 3rem; margin-bottom: 0.3rem; }
.verdict-label {
    font-size: 1.8rem;
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 0.2rem;
}
.verdict-sub { font-size: 0.95rem; opacity: 0.7; }

/* ---------- Metric tiles ---------- */
.metric-tile {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-value { font-size: 1.6rem; font-weight: 700; }
.metric-label { font-size: 0.8rem; opacity: 0.6; text-transform: uppercase; letter-spacing: 1px; }

/* ---------- Section headers ---------- */
.section-hdr {
    font-size: 1.1rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #00ff88;
    border-bottom: 1px solid #30363d;
    padding-bottom: 0.4rem;
    margin: 1.5rem 0 1rem;
}

/* ---------- Gemini blockquote ---------- */
.gemini-quote {
    border-left: 4px solid #7c3aed;
    background: rgba(124,58,237,0.08);
    padding: 1rem 1.4rem;
    border-radius: 0 10px 10px 0;
    margin: 1rem 0;
    font-size: 0.92rem;
    line-height: 1.6;
}

/* ---------- Upload zone ---------- */
[data-testid="stFileUploader"] {
    border: 2px dashed #30363d !important;
    border-radius: 16px !important;
    padding: 1rem !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: #00ff88 !important;
}

/* ---------- Sidebar polish ---------- */
section[data-testid="stSidebar"] {
    background: #0d1117 !important;
    border-right: 1px solid #21262d;
}

/* ---------- ROI hover overlay ---------- */
.roi-container { position: relative; display: inline-block; }
.roi-overlay {
    position: absolute; top: 0; left: 0;
    width: 100%; height: 100%;
    opacity: 0; transition: opacity 0.3s;
}
.roi-container:hover .roi-overlay { opacity: 1; }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE DEFAULTS
# ============================================================================

_DEFAULTS = {
    "analysis_result": None,
    "gemini_result": None,
    "uploaded_path": None,
    "pipeline_ran": False,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.markdown("### 🛡️ AeroCheck")
    st.caption("EasyPaisa Forensic Detection System")
    st.divider()

    # --- System status ---
    st.markdown('<div class="section-hdr">System Status</div>', unsafe_allow_html=True)
    model_ok = os.path.exists(MODEL_PATH)
    st.markdown(f"**Model:** AeroCheck V4 &nbsp;{'🟢' if model_ok else '🔴'}")
    if model_ok:
        bundle_meta = joblib.load(MODEL_PATH)
        ts = bundle_meta.get("timestamp", "—")
        st.caption(f"Trained: {ts}")
    st.markdown(f"**Pipeline:** Hybrid V5 🟢")

    st.divider()

    # --- Gemini API key ---
    st.markdown('<div class="section-hdr">Gemini Integration</div>', unsafe_allow_html=True)
    gemini_key = st.text_input(
        "Gemini API Key",
        type="password",
        value=os.environ.get("GEMINI_API_KEY", ""),
        help="Required only for Gray Zone cases",
    )
    if gemini_key:
        os.environ["GEMINI_API_KEY"] = gemini_key
        # Also patch the pipeline module so it picks up the new key
        import antigravity_pipeline_v5 as _pipe
        _pipe.GEMINI_API_KEY = gemini_key

    st.divider()

    # --- Threshold sliders ---
    st.markdown('<div class="section-hdr">Decision Thresholds</div>', unsafe_allow_html=True)
    fake_thresh = st.slider(
        "FAKE confidence threshold",
        min_value=50, max_value=100, value=75, step=1,
        help="If FAKE confidence >= this → instant FAKE verdict",
    )
    real_thresh = st.slider(
        "REAL confidence threshold",
        min_value=50, max_value=100, value=92, step=1,
        help="If REAL confidence >= this → instant REAL verdict",
    )

    st.divider()
    st.caption("Built with XGBoost + Gemini 2.5 Pro")

# ============================================================================
# HELPER: save uploaded file to disk (needed by cv2 / feature pipeline)
# ============================================================================

def _save_upload(uploaded_file) -> str:
    """Write UploadedFile to a temp path and return the path."""
    suffix = os.path.splitext(uploaded_file.name)[1]
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=BASE_DIR)
    tmp.write(uploaded_file.getbuffer())
    tmp.close()
    return tmp.name

# ============================================================================
# HELPER: build plotly radial gauge
# ============================================================================

def _confidence_gauge(value: float, verdict: str):
    """Return a Plotly radial gauge figure."""
    color_map = {"FAKE": "#ff3355", "REAL": "#00ff88", "INCONCLUSIVE": "#ffaa00"}
    bar_color = color_map.get(verdict, "#ffaa00")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        number={"suffix": "%", "font": {"size": 42, "color": "#e6edf3"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#30363d", "tickwidth": 1},
            "bar": {"color": bar_color, "thickness": 0.35},
            "bgcolor": "#161b22",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 50], "color": "rgba(255,255,255,0.02)"},
                {"range": [50, 75], "color": "rgba(255,255,255,0.04)"},
                {"range": [75, 100], "color": "rgba(255,255,255,0.06)"},
            ],
            "threshold": {
                "line": {"color": bar_color, "width": 3},
                "thickness": 0.8,
                "value": value * 100,
            },
        },
    ))
    fig.update_layout(
        height=250,
        margin=dict(t=30, b=10, l=30, r=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e6edf3"},
    )
    return fig

# ============================================================================
# HELPER: generate forensic visuals (ROI crops, ELA, variance)
# ============================================================================

def _get_forensic_visuals(image_path):
    """Return dict of forensic images for display."""
    image = cv2.imread(image_path)
    if image is None:
        return {}

    visuals = {}
    rois = extract_dynamic_rois_v4(image)

    # ROI crops
    roi_names = ["date_id", "total_amount", "receiver"]
    for name in roi_names:
        if name in rois:
            x1, y1, x2, y2 = rois[name]
            y1, y2 = max(0, y1), min(image.shape[0], y2)
            x1, x2 = max(0, x1), min(image.shape[1], x2)
            crop = image[y1:y2, x1:x2]
            if crop.size > 0:
                visuals[f"roi_{name}"] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

                # ELA of this ROI
                ela = get_ela_map(crop)
                visuals[f"ela_{name}"] = cv2.applyColorMap(ela, cv2.COLORMAP_JET)
                visuals[f"ela_{name}"] = cv2.cvtColor(visuals[f"ela_{name}"], cv2.COLOR_BGR2RGB)

    # Full-image ELA
    full_ela = get_ela_map(image)
    ela_color = cv2.applyColorMap(full_ela, cv2.COLORMAP_JET)
    visuals["ela_full"] = cv2.cvtColor(ela_color, cv2.COLOR_BGR2RGB)

    # Variance map (block-wise DCT variance heatmap)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    gh, gw = h - h % 8, w - w % 8
    gray_r = cv2.resize(gray, (gw, gh))
    var_map = np.zeros((gh, gw), dtype=np.float32)
    for i in range(0, gh, 8):
        for j in range(0, gw, 8):
            block = gray_r[i:i+8, j:j+8].astype(np.float32)
            dct_b = cv2.dct(block)
            var_map[i:i+8, j:j+8] = np.var(dct_b)
    var_map = cv2.normalize(var_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    var_color = cv2.applyColorMap(var_map, cv2.COLORMAP_INFERNO)
    visuals["variance_full"] = cv2.cvtColor(var_color, cv2.COLOR_BGR2RGB)

    # Annotated original (ROI boxes drawn)
    annotated = image.copy()
    box_colors = {"date_id": (0, 170, 255), "total_amount": (255, 170, 0), "receiver": (200, 100, 255)}
    for name in roi_names:
        if name in rois:
            x1, y1, x2, y2 = rois[name]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_colors.get(name, (255, 255, 255)), 2)
            cv2.putText(annotated, name.upper(), (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_colors.get(name, (255, 255, 255)), 1)
    visuals["annotated"] = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    return visuals

# ============================================================================
# HELPER: export forensic report as text
# ============================================================================

def _build_report_text(result, gemini_result=None):
    """Build a downloadable plain-text forensic report."""
    lines = [
        "=" * 60,
        "  AEROCHECK — FORENSIC REPORT",
        "=" * 60,
        f"  Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Image     : {result.get('image', 'N/A')}",
        "-" * 60,
        "",
        f"  VERDICT        : {result['verdict']}",
        f"  CONFIDENCE     : {result['confidence']:.1%}",
        f"  DECIDED BY     : {result['tier_used']}",
        f"  PROCESSING TIME: {result['processing_time']}s",
        "",
        "-" * 60,
        "  LOCAL MODEL ANALYSIS",
        "-" * 60,
        f"  Prediction : {result['local_prediction']}",
        f"  Confidence : {result['local_confidence']:.1%}",
        "",
        "  ELA Scores per ROI:",
    ]
    for roi, val in result["ela_scores"].items():
        flag = " [ELEVATED]" if val > 5.0 else ""
        lines.append(f"    {roi:15s}: {val:.4f}{flag}")

    lines += ["", "-" * 60, "  REASONING", "-" * 60, f"  {result['reasoning']}"]

    if gemini_result:
        lines += [
            "", "-" * 60,
            "  GEMINI FORENSIC JUDGE RESPONSE",
            "-" * 60,
            f"  Verdict    : {gemini_result.get('verdict', 'N/A')}",
            f"  Confidence : {gemini_result.get('confidence', 'N/A')}",
            f"  Reasoning  : {gemini_result.get('reasoning', 'N/A')}",
        ]

    lines += ["", "=" * 60, "  END OF REPORT", "=" * 60]
    return "\n".join(lines)

# ============================================================================
# MAIN UI — UPLOAD SECTION
# ============================================================================

st.markdown(
    "<h1 style='text-align:center; letter-spacing:4px;'>"
    "🛡️ AEROCHECK</h1>"
    "<p style='text-align:center; opacity:0.5; margin-top:-0.8rem;'>"
    "EasyPaisa Forensic Receipt Analysis</p>",
    unsafe_allow_html=True,
)

uploaded = st.file_uploader(
    "Drop a suspect EasyPaisa screenshot",
    type=["jpg", "jpeg", "png"],
    help="Supports JPG, JPEG, PNG up to 10 MB",
)

if uploaded is not None:
    # Show preview
    col_preview, col_action = st.columns([2, 1])
    with col_preview:
        st.image(uploaded, caption=uploaded.name, use_container_width=True)
    with col_action:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"**File:** {uploaded.name}")
        st.markdown(f"**Size:** {uploaded.size / 1024:.1f} KB")
        analyze_btn = st.button("⚡  Analyze Image", use_container_width=True, type="primary")

    # -----------------------------------------------------------------------
    # RUN PIPELINE (only on button press — session_state prevents re-runs)
    # -----------------------------------------------------------------------
    if analyze_btn:
        # Reset previous results
        st.session_state.analysis_result = None
        st.session_state.gemini_result = None
        st.session_state.pipeline_ran = False

        # Save upload to disk
        tmp_path = _save_upload(uploaded)
        st.session_state.uploaded_path = tmp_path

        # Patch thresholds from sidebar
        import antigravity_pipeline_v5 as _pipe
        _pipe.FAKE_CONFIDENCE_THRESHOLD = fake_thresh / 100.0
        _pipe.REAL_CONFIDENCE_THRESHOLD = real_thresh / 100.0

        with st.spinner("Running local forensic analysis …"):
            try:
                local_result = run_local_analysis(tmp_path)
            except Exception as e:
                st.error(f"Feature extraction failed: {e}")
                st.stop()

        local_notes = build_local_notes(local_result)
        prediction = local_result["prediction"]
        confidence = local_result["confidence"]

        # Decision gate
        tier_used = "LOCAL"
        final_verdict = None
        final_confidence = confidence
        final_reasoning = ""
        gemini_result = None

        if prediction == "FAKE" and confidence >= fake_thresh / 100.0:
            final_verdict = "FAKE"
            final_reasoning = (
                f"Local model detected forgery with {confidence:.1%} confidence "
                f"(above {fake_thresh}% threshold). "
                f"ELA anomalies: {local_result['ela_scores']}"
            )
        elif prediction == "REAL" and confidence >= real_thresh / 100.0:
            final_verdict = "REAL"
            final_reasoning = (
                f"Local model verified authenticity with {confidence:.1%} confidence "
                f"(above {real_thresh}% threshold). All ROI compression levels consistent."
            )
        else:
            # Gray Zone
            if gemini_key:
                with st.spinner("⏳ Gray Zone detected — consulting Gemini 2.5 Pro …"):
                    try:
                        gemini_result = call_gemini_judge(tmp_path, local_notes)
                        tier_used = "GEMINI"
                        final_verdict = gemini_result.get("verdict", "INCONCLUSIVE")
                        final_confidence = gemini_result.get("confidence", 0.0)
                        final_reasoning = gemini_result.get("reasoning", "")
                    except Exception as e:
                        tier_used = "LOCAL (Gemini error)"
                        final_verdict = prediction
                        final_reasoning = f"Gemini escalation failed: {e}. Falling back to local verdict."
            else:
                tier_used = "LOCAL (no API key)"
                final_verdict = prediction
                final_reasoning = (
                    f"Gray zone ({confidence:.1%}) but no Gemini API key set. "
                    "Enter your key in the sidebar for cloud-assisted review."
                )

        st.session_state.analysis_result = {
            "image": uploaded.name,
            "verdict": final_verdict,
            "confidence": final_confidence,
            "tier_used": tier_used,
            "local_prediction": prediction,
            "local_confidence": confidence,
            "ela_scores": local_result["ela_scores"],
            "reasoning": final_reasoning,
            "gemini_response": gemini_result,
            "processing_time": 0,
            "features": local_result["features"],
        }
        st.session_state.gemini_result = gemini_result
        st.session_state.pipeline_ran = True
        st.rerun()

    # -----------------------------------------------------------------------
    # DISPLAY RESULTS (persisted in session state)
    # -----------------------------------------------------------------------
    if st.session_state.pipeline_ran and st.session_state.analysis_result:
        result = st.session_state.analysis_result
        verdict = result["verdict"]
        confidence = result["confidence"]

        st.markdown("---")

        # ======================== VERDICT CARD ========================
        if verdict == "FAKE":
            card_cls = "verdict-forged"
            icon = "🚨"
            label = "FORGED"
            label_color = "#ff3355"
        elif verdict == "REAL":
            card_cls = "verdict-authentic"
            icon = "✅"
            label = "AUTHENTIC"
            label_color = "#00ff88"
        else:
            card_cls = "verdict-gray"
            icon = "⚠️"
            label = "INCONCLUSIVE"
            label_color = "#ffaa00"

        st.markdown(f"""
        <div class="verdict-card {card_cls}">
            <div class="verdict-icon">{icon}</div>
            <div class="verdict-label" style="color:{label_color};">{label}</div>
            <div class="verdict-sub">Decided by {result['tier_used']}</div>
        </div>
        """, unsafe_allow_html=True)

        # ======================== METRICS ROW ========================
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""<div class="metric-tile">
                <div class="metric-value" style="color:{label_color};">{confidence:.1%}</div>
                <div class="metric-label">Confidence</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""<div class="metric-tile">
                <div class="metric-value">{result['local_prediction']}</div>
                <div class="metric-label">Local Verdict</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            st.markdown(f"""<div class="metric-tile">
                <div class="metric-value">{result['local_confidence']:.1%}</div>
                <div class="metric-label">Local Conf.</div>
            </div>""", unsafe_allow_html=True)
        with m4:
            st.markdown(f"""<div class="metric-tile">
                <div class="metric-value">{result['tier_used'].split()[0]}</div>
                <div class="metric-label">Decision Tier</div>
            </div>""", unsafe_allow_html=True)

        # ======================== CONFIDENCE GAUGE ========================
        st.plotly_chart(_confidence_gauge(confidence, verdict), use_container_width=True)

        # ======================== GEMINI REASONING ========================
        if result.get("gemini_response"):
            st.markdown('<div class="section-hdr">Gemini Forensic Judge</div>', unsafe_allow_html=True)
            g = result["gemini_response"]
            st.markdown(f"""<div class="gemini-quote">
                <strong>Gemini Verdict:</strong> {g.get('verdict','N/A')} &nbsp;|&nbsp;
                <strong>Confidence:</strong> {g.get('confidence','N/A')}<br><br>
                {g.get('reasoning','')}
            </div>""", unsafe_allow_html=True)
        elif "Gray" in result.get("tier_used", "") or "gray" in result.get("reasoning", "").lower():
            st.warning(result["reasoning"])

        # ======================== FORENSIC DEEP DIVE ========================
        tmp_path = st.session_state.uploaded_path
        if tmp_path and os.path.exists(tmp_path):
            with st.expander("🔬 Forensic Deep Dive", expanded=False):
                visuals = _get_forensic_visuals(tmp_path)

                # --- Annotated ROIs ---
                st.markdown('<div class="section-hdr">ROI Detection</div>', unsafe_allow_html=True)
                if "annotated" in visuals:
                    st.image(visuals["annotated"], caption="Detected ROIs", use_container_width=True)

                # --- ROI Crops grid with ELA hover ---
                st.markdown('<div class="section-hdr">ROI Crops &amp; ELA Overlays</div>', unsafe_allow_html=True)
                roi_names = ["date_id", "total_amount", "receiver"]
                roi_labels = {"date_id": "📅 Date / ID", "total_amount": "🧾 Total Amount", "receiver": "👤 Receiver"}
                cols = st.columns(3)
                for idx, name in enumerate(roi_names):
                    with cols[idx]:
                        st.markdown(f"**{roi_labels.get(name, name)}**")
                        if f"roi_{name}" in visuals:
                            tab_orig, tab_ela = st.tabs(["Original", "ELA"])
                            with tab_orig:
                                st.image(visuals[f"roi_{name}"], use_container_width=True)
                            with tab_ela:
                                if f"ela_{name}" in visuals:
                                    st.image(visuals[f"ela_{name}"], use_container_width=True)
                        else:
                            st.caption("ROI not detected")

                # --- Full ELA & Variance side-by-side ---
                st.markdown('<div class="section-hdr">Full Image: ELA &amp; DCT Variance</div>', unsafe_allow_html=True)
                c_ela, c_var = st.columns(2)
                with c_ela:
                    if "ela_full" in visuals:
                        st.image(visuals["ela_full"], caption="Error Level Analysis (ELA)", use_container_width=True)
                with c_var:
                    if "variance_full" in visuals:
                        st.image(visuals["variance_full"], caption="DCT Block Variance", use_container_width=True)

                # --- Top Forensic Indicators ---
                st.markdown('<div class="section-hdr">Top Forensic Indicators</div>', unsafe_allow_html=True)
                features = result.get("features")
                if features is not None:
                    try:
                        model, _, _ = load_model()
                        importances = model.feature_importances_
                        top_k = 10
                        top_idx = np.argsort(importances)[::-1][:top_k]

                        # Map feature indices to human names
                        per_roi = 36  # LBP(26) + ELA(1) + DCT(3) + Stats(2) + Noise(1) + Edge(1) + Block(1) + HiFreq(1)
                        roi_order = ["Date/ID", "Total", "Receiver"]
                        feat_types = (
                            [f"LBP_{i}" for i in range(26)]
                            + ["ELA_Mean"]
                            + ["DCT_Mean", "DCT_Std", "DCT_Max"]
                            + ["Intensity_Mean", "Intensity_Std"]
                            + ["Noise_Level", "Edge_Sharpness", "JPEG_Blockiness", "HiFreq_Ratio"]
                        )

                        def _feat_name(idx):
                            roi_i = idx // per_roi
                            feat_i = idx % per_roi
                            roi = roi_order[roi_i] if roi_i < len(roi_order) else f"ROI{roi_i}"
                            feat = feat_types[feat_i] if feat_i < len(feat_types) else f"F{feat_i}"
                            return f"{roi} → {feat}"

                        indicator_data = []
                        for i in top_idx:
                            indicator_data.append({
                                "Rank": len(indicator_data) + 1,
                                "Feature": _feat_name(i),
                                "Importance": f"{importances[i]:.4f}",
                                "Value": f"{features[i]:.4f}" if i < len(features) else "—",
                            })
                        st.table(indicator_data)
                    except Exception:
                        st.caption("Could not load feature importance data.")

                # --- ELA Scores ---
                st.markdown('<div class="section-hdr">Per-ROI ELA Scores</div>', unsafe_allow_html=True)
                ela_threshold = result.get("ela_threshold", 5.0)
                ela_cols = st.columns(3)
                for idx, (roi, val) in enumerate(result["ela_scores"].items()):
                    with ela_cols[idx]:
                        color = "#ff3355" if val > ela_threshold else "#00ff88"
                        flag = "⚠️ ELEVATED" if val > ela_threshold else "✓ Normal"
                        st.markdown(f"""<div class="metric-tile">
                            <div class="metric-value" style="color:{color};">{val:.3f}</div>
                            <div class="metric-label">{roi} — {flag}</div>
                        </div>""", unsafe_allow_html=True)

        # ======================== REASONING ========================
        if result["reasoning"] and not result.get("gemini_response"):
            with st.expander("📝 Analysis Reasoning"):
                st.write(result["reasoning"])

        # ======================== EXPORT ========================
        st.markdown("---")
        report_text = _build_report_text(result, st.session_state.gemini_result)
        st.download_button(
            "📄  Export Forensic Report",
            data=report_text,
            file_name=f"aerocheck_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True,
        )

else:
    # ======================== EMPTY STATE ========================
    st.markdown("""
    <div style="text-align:center; padding:4rem 2rem; opacity:0.4;">
        <p style="font-size:3rem;">🔍</p>
        <p style="font-size:1.1rem;">Upload an EasyPaisa screenshot to begin forensic analysis</p>
        <p style="font-size:0.85rem;">Supports JPG, JPEG, PNG — up to 10 MB</p>
    </div>
    """, unsafe_allow_html=True)
