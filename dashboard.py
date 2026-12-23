# ============================================================
# dashboard.py — UPGRADED VERSION
# AI-Powered Intrusion Detection System
# ============================================================

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import os
import time
import io

st.set_page_config(
    page_title="AI-Powered IDS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Professional CSS (LIGHT THEME) ──────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&family=Inter:wght@300;400;500&display=swap');

.stApp { background: #f4f6f9 !important; }
section[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid rgba(0,102,255,0.15);
}
.ids-header {
    background: linear-gradient(135deg, #ffffff, #eef2f7);
    border: 1px solid rgba(0,102,255,0.2);
    border-radius: 12px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
}
.ids-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2.4rem;
    font-weight: 700;
    color: #0066cc;
    letter-spacing: 3px;
    margin: 0;
    text-shadow: none;
}
.ids-subtitle {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.8rem;
    color: #475569;
    margin-top: 4px;
    letter-spacing: 1px;
}
.status-online {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(0,200,120,0.1);
    border: 1px solid rgba(0,200,120,0.3);
    border-radius: 20px;
    padding: 4px 14px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    color: #0a9e5c;
    margin-top: 10px;
}
.pulse {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #0a9e5c;
    box-shadow: 0 0 8px #0a9e5c;
    display: inline-block;
    animation: pulse 1.5s infinite;
}
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }

/* Metric cards */
.mcard {
    background: #ffffff;
    border: 1px solid rgba(0,102,255,0.15);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    text-align: center;
    margin: 4px 0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
.mcard-label {
    font-family: 'Inter', sans-serif;
    font-size: 0.65rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}
.mcard-value {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2.2rem;
    font-weight: 700;
    line-height: 1.1;
}
.blue   { color: #0066cc; }
.green  { color: #0a9e5c; }
.red    { color: #d92d4c; }
.amber  { color: #d98600; }
.purple { color: #7c5cd6; }

/* Section headers */
.sec-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: 1.1rem;
    font-weight: 600;
    color: #0066cc;
    letter-spacing: 2px;
    text-transform: uppercase;
    border-bottom: 1px solid rgba(0,102,255,0.2);
    padding-bottom: 6px;
    margin-bottom: 12px;
}

/* Terminal log */
.terminal {
    background: #f8fafc;
    border: 1px solid rgba(0,102,255,0.2);
    border-radius: 8px;
    padding: 1rem;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    max-height: 300px;
    overflow-y: auto;
    line-height: 1.8;
    color: #1e293b;
}
.log-ok  { color: #17803d; }
.log-atk { color: #c2650a; }
.log-zd  { color: #c22d4c; font-weight: bold; }
.log-ts  { color: #94a3b8; margin-right: 8px; }

/* Alert banners */
.alert-red {
    background: rgba(217,45,76,0.08);
    border: 1px solid rgba(217,45,76,0.4);
    border-radius: 8px;
    padding: 10px 14px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.8rem;
    color: #c22d4c;
}
.alert-amber {
    background: rgba(217,134,0,0.08);
    border: 1px solid rgba(217,134,0,0.35);
    border-radius: 8px;
    padding: 10px 14px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.8rem;
    color: #b06e00;
}
.alert-green {
    background: rgba(10,158,92,0.08);
    border: 1px solid rgba(10,158,92,0.3);
    border-radius: 8px;
    padding: 10px 14px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.8rem;
    color: #0a9e5c;
}

/* Threat gauge */
.gauge-wrap {
    background: rgba(0,0,0,0.06);
    border-radius: 20px;
    height: 12px;
    overflow: hidden;
    margin: 8px 0;
}
.gauge-fill {
    height: 100%;
    border-radius: 20px;
    transition: width 0.6s ease;
}

/* Sidebar */
.sidebar-stat {
    background: rgba(0,102,255,0.05);
    border: 1px solid rgba(0,102,255,0.1);
    border-radius: 8px;
    padding: 10px 14px;
    margin: 6px 0;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    color: #334155;
}
.sidebar-stat span { color: #0066cc; float: right; }

/* Fix caption/paragraph contrast on light bg */
p, .stCaption, [data-testid="stCaptionContainer"] {
    color: #475569 !important;
}

/* Tab styling */
.stTabs [data-baseweb="tab"] {
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 0.9rem !important;
    letter-spacing: 1px !important;
    font-weight: 600 !important;
    color: #334155 !important;
}
.stTabs [aria-selected="true"] {
    color: #0066cc !important;
}

button[data-testid="baseButton-primary"] {
    background: linear-gradient(135deg, #0066ff, #00a3ff) !important;
    border: none !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 2px !important;
    font-size: 1rem !important;
    color: #ffffff !important;
}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
    background: #f1f5f9 !important;
    border: 1px dashed rgba(0,102,255,0.3) !important;
}
[data-testid="stFileUploaderDropzone"] * {
    color: #1e293b !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: #0066cc !important;
    color: #ffffff !important;
}

/* Uploaded file chip */
[data-testid="stFileUploaderFile"] {
    background: #ffffff !important;
    border: 1px solid rgba(0,102,255,0.2) !important;
    border-radius: 8px !important;
}
[data-testid="stFileUploaderFile"] * {
    color: #1e293b !important;
}
[data-testid="stFileUploaderFileName"] {
    color: #1e293b !important;
}
small { color: #64748b !important; }

/* Expander ("Preview uploaded data") */
[data-testid="stExpander"] {
    background: #ffffff !important;
    border: 1px solid rgba(0,102,255,0.15) !important;
    border-radius: 8px !important;
}
[data-testid="stExpander"] summary {
    color: #1e293b !important;
}
[data-testid="stExpander"] svg {
    fill: #1e293b !important;
}

/* Spinner text */
[data-testid="stSpinner"] {
    color: #1e293b !important;
}
[data-testid="stSpinner"] p {
    color: #1e293b !important;
}

/* Markdown tables (Tech Stack etc.) */
[data-testid="stMarkdownContainer"] table {
    color: #1e293b !important;
    background: #ffffff !important;
}
[data-testid="stMarkdownContainer"] th {
    color: #0066cc !important;
    background: #f1f5f9 !important;
    border: 1px solid rgba(0,102,255,0.15) !important;
}
[data-testid="stMarkdownContainer"] td {
    color: #1e293b !important;
    border: 1px solid rgba(0,102,255,0.1) !important;
}

/* Selectbox / dropdown */
div[data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 1px solid rgba(0,102,255,0.3) !important;
    color: #1e293b !important;
}

/* Sidebar labels */
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p {
    color: #1e293b !important;
}

/* Top toolbar / header bar */
header[data-testid="stHeader"] {
    background: #ffffff !important;
    border-bottom: 1px solid rgba(0,102,255,0.1) !important;
}

</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────
SAVE_DIR = "models/"

ATTACK_NAMES = {
    0: 'Normal', 1: 'DoS', 2: 'Exploits',
    3: 'Fuzzers', 4: 'Generic', 5: 'Reconnaissance',
    6: 'Shellcode', 7: 'Worms', 8: 'Backdoor', 9: 'Analysis'
}

ATTACK_SEVERITY = {
    'Normal': 'green', 'Reconnaissance': 'amber', 'Analysis': 'amber',
    'Fuzzers': 'amber', 'Generic': 'amber', 'DoS': 'red',
    'Exploits': 'red', 'Shellcode': 'red', 'Worms': 'red', 'Backdoor': 'red'
}

# ── Load models ───────────────────────────────────────────────
@st.cache_resource
def load_models():
    xgb_model   = joblib.load(os.path.join(SAVE_DIR, 'xgboost_model.pkl'))
    autoencoder = tf.keras.models.load_model(os.path.join(SAVE_DIR, 'autoencoder.h5'), compile=False)
    metadata    = joblib.load(os.path.join(SAVE_DIR, 'autoencoder_metadata.pkl'))
    scaler      = joblib.load(os.path.join(SAVE_DIR, 'scaler.pkl'))
    explainer   = joblib.load(os.path.join(SAVE_DIR, 'shap_explainer.pkl'))
    return xgb_model, autoencoder, metadata, scaler, explainer

# ── Helpers ───────────────────────────────────────────────────
def add_anomaly_feature(autoencoder, X, metadata):
    reconstructed = autoencoder.predict(X, verbose=0)
    mse           = np.mean(np.square(X - reconstructed), axis=1)
    score         = (mse - metadata['mse_min']) / (metadata['mse_max'] - metadata['mse_min'] + 1e-6)
    score         = np.clip(score, 0, 1)
    return np.column_stack([X, score]), score

def predict(X_raw, xgb_model, autoencoder, metadata, scaler):
    X_scaled          = scaler.transform(X_raw)
    X_full, ae_scores = add_anomaly_feature(autoencoder, X_scaled, metadata)
    predictions       = xgb_model.predict(X_full)
    probabilities     = xgb_model.predict_proba(X_full)
    confidence        = probabilities.max(axis=1)
    return predictions, confidence, ae_scores, X_full

def threat_level(attack_pct, zeroday_pct):
    score = attack_pct * 0.7 + zeroday_pct * 0.3
    if score < 10:   return "LOW",      "#0a9e5c", score
    elif score < 35: return "MODERATE", "#d98600", score
    elif score < 65: return "HIGH",     "#e0670f", score
    else:            return "CRITICAL", "#d92d4c", score

def metric_card(label, value, color="blue"):
    return f"""
    <div class="mcard">
        <div class="mcard-label">{label}</div>
        <div class="mcard-value {color}">{value}</div>
    </div>"""

def export_csv(results_df):
    return results_df.to_csv(index=False).encode('utf-8')

# ── MAIN ─────────────────────────────────────────────────────
def main():

    # ── Load ─────────────────────────────────────────────────
    xgb_model, autoencoder, metadata, scaler, explainer = load_models()

    # ── Header ───────────────────────────────────────────────
    st.markdown("""
    <div class="ids-header">
        <div class="ids-title">🛡️ AI-POWERED IDS</div>
        <div class="ids-subtitle">AUTOENCODER + XGBOOST + SHAP &nbsp;|&nbsp; HYBRID INTRUSION DETECTION SYSTEM</div>
        <div class="status-online"><span class="pulse"></span> SYSTEM ONLINE &nbsp;|&nbsp; MODELS LOADED &nbsp;|&nbsp; READY FOR DETECTION</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────
    with st.sidebar:
        st.markdown('<div class="sec-title">⚙ System Config</div>', unsafe_allow_html=True)

        _default_thr = float(round(
            (metadata['threshold'] - metadata['mse_min']) /
            (metadata['mse_max'] - metadata['mse_min'] + 1e-6), 4))
        anomaly_threshold = st.slider("Zero-Day Threshold (normalized score)",
                                      0.0, 0.5, _default_thr, 0.001)
        stream_speed = st.select_slider(
            "Stream Speed",
            options=[0.05, 0.1, 0.2, 0.5, 1.0],
            value=0.2,
            format_func=lambda x: f"{x}s/packet"
        )

        st.divider()

        # ── Live Clock ────────────────────────────────────
        st.markdown('<div class="sec-title">🕐 System Time</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:#f8fafc;border:1px solid rgba(0,102,255,0.2);
             border-radius:10px;padding:1rem;text-align:center;">
            <div style="font-family:'Share Tech Mono',monospace;
                 font-size:1.6rem;color:#0066cc;letter-spacing:3px;">
                {time.strftime("%H:%M:%S")}
            </div>
            <div style="font-family:'Share Tech Mono',monospace;
                 font-size:0.7rem;color:#64748b;margin-top:4px;">
                {time.strftime("%d %B %Y")}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        # ── Threat Color Legend ───────────────────────────
        st.markdown('<div class="sec-title">🎯 Attack Levels</div>', unsafe_allow_html=True)
        for label, color, desc in [
            ("CRITICAL", "#d92d4c", "Shellcode / Worms / Backdoor"),
            ("HIGH",     "#e0670f", "DoS / Exploits"),
            ("MODERATE", "#d98600", "Fuzzers / Generic"),
            ("LOW",      "#c9a400", "Reconnaissance / Analysis"),
            ("NORMAL",   "#0a9e5c", "Legitimate Traffic"),
        ]:
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;
                 padding:7px 10px;margin:4px 0;
                 background:rgba(0,0,0,0.02);
                 border-left:3px solid {color};
                 border-radius:0 6px 6px 0;">
                <div style="font-family:'Rajdhani',sans-serif;
                     font-size:0.8rem;font-weight:700;
                     color:{color};min-width:70px;">{label}</div>
                <div style="font-family:'Share Tech Mono',monospace;
                     font-size:0.65rem;color:#64748b;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        # ── Quick Tips ────────────────────────────────────
        st.markdown('<div class="sec-title">💡 Quick Guide</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-family:'Share Tech Mono',monospace;
             font-size:0.68rem;color:#64748b;line-height:2;">
        📁 <span style="color:#334155">Upload CSV</span> → instant detect<br>
        🔴 <span style="color:#334155">Live Monitor</span> → stream packets<br>
        📊 <span style="color:#334155">SHAP tab</span> → why each decision<br>
        📈 <span style="color:#334155">Performance</span> → model accuracy<br>
        ⬇️ <span style="color:#334155">Download</span> → export results
        </div>
        """, unsafe_allow_html=True)
    # ── Tabs ─────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📁  Upload & Detect",
        "📊  SHAP Explanations",
        "📈  Model Performance",
        "ℹ️   How It Works",
        "🔴  Live Monitor"
    ])

    # ══════════════════════════════════════════════════════════
    # TAB 1 — Upload & Detect
    # ══════════════════════════════════════════════════════════
    with tab1:
        st.markdown('<div class="sec-title">Upload Network Traffic CSV</div>', unsafe_allow_html=True)
        st.caption("Upload a CSV file or run demo with sample data. The system classifies each packet as normal or an attack.")

        uploaded = st.file_uploader("Choose a CSV file", type=['csv'])

        if uploaded:
            df = pd.read_csv(uploaded)
            st.success(f"✅ Loaded {len(df)} traffic samples from {uploaded.name}")
            with st.expander("Preview uploaded data"):
                st.dataframe(df.head(10), use_container_width=True)

            # TWO buttons — analyse all at once OR stream live
            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                analyse_btn = st.button("🔍 ANALYSE TRAFFIC", type="primary")
            with col_btn2:
                stream_btn = st.button("📡 STREAM AS LIVE FEED")

            # ── Button 1: Analyse all at once ─────────────────
            if analyse_btn:
                with st.spinner("Running detection pipeline..."):
                    try:
                        drop_cols = ['label', 'attack_cat', 'id',
                                     'srcip', 'dstip', 'stime', 'ltime']
                        X = df.drop(
                            columns=[c for c in drop_cols
                                     if c in df.columns],
                            errors='ignore')

                        from sklearn.preprocessing import LabelEncoder
                        le = LabelEncoder()
                        for col in ['proto', 'service', 'state']:
                            if col in X.columns:
                                X[col] = le.fit_transform(
                                    X[col].astype(str))

                        X = X.select_dtypes(
                            include=[np.number]).fillna(0)
                        preds, conf, ae_scores, X_full = predict(
                            X.values, xgb_model,
                            autoencoder, metadata, scaler)

                        _show_results(preds, conf,
                                      ae_scores, anomaly_threshold, None)

                        results_df = pd.DataFrame({
                            'Sample':        range(len(preds)),
                            'Prediction':    [ATTACK_NAMES[p]
                                              for p in preds],
                            'Confidence':    [f"{c*100:.1f}%"
                                              for c in conf],
                            'Anomaly Score': [f"{s:.3f}"
                                              for s in ae_scores],
                            'Zero-Day':      ["YES" if s > anomaly_threshold
                                              else "NO"
                                              for s in ae_scores],
                            'Severity':      [ATTACK_SEVERITY.get(
                                              ATTACK_NAMES[p],
                                              'green').upper()
                                              for p in preds]
                        })
                        st.markdown(
                            '<div class="sec-title">Full Results</div>',
                            unsafe_allow_html=True)
                        st.dataframe(results_df,
                                     use_container_width=True,
                                     hide_index=True)
                        csv_data = export_csv(results_df)
                        st.download_button(
                            "⬇️ Download Detection Report (CSV)",
                            data=csv_data,
                            file_name="ids_detection_report.csv",
                            mime="text/csv"
                        )
                    except Exception as e:
                        st.error(f"Error: {e}")

            # ── Button 2: Stream as live feed ─────────────────
            if stream_btn:
                try:
                    drop_cols = ['label', 'attack_cat', 'id',
                                 'srcip', 'dstip', 'stime', 'ltime']

                    # Keep actual labels if available
                    y_col = None
                    if 'attack_cat' in df.columns:
                        y_col = df['attack_cat'].copy()
                    elif 'label' in df.columns:
                        y_col = df['label'].copy()

                    X = df.drop(
                        columns=[c for c in drop_cols
                                 if c in df.columns],
                        errors='ignore')

                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    for col in ['proto', 'service', 'state']:
                        if col in X.columns:
                            X[col] = le.fit_transform(
                                X[col].astype(str))

                    X     = X.select_dtypes(
                                include=[np.number]).fillna(0)
                    X_arr = X.values

                    # Limit to 500 for speed
                    max_stream = min(500, len(X_arr))
                    st.info(
                        f"Streaming first {max_stream} packets "
                        f"from {len(X_arr)} total samples")

                    st.markdown(
                        '<div class="sec-title">Live Feed</div>',
                        unsafe_allow_html=True)

                    m1, m2, m3, m4     = st.columns(4)
                    box_total          = m1.empty()
                    box_normal         = m2.empty()
                    box_attack         = m3.empty()
                    box_zeroday        = m4.empty()
                    threat_placeholder = st.empty()
                    banner             = st.empty()

                    st.markdown(
                        '<div class="sec-title">Packet Terminal</div>',
                        unsafe_allow_html=True)
                    terminal_box = st.empty()

                    st.markdown(
                        '<div class="sec-title">Live Attack Distribution</div>',
                        unsafe_allow_html=True)
                    chart_box = st.empty()

                    log_lines     = []
                    attack_counts = {n: 0 for n in ATTACK_NAMES.values()}
                    total_c = normal_c = attack_c = zeroday_c = 0
                    atk_pct = zd_pct = 0
                    t_level = "Low"

                    for i in range(max_stream):
                        row             = X_arr[i:i+1]
                        X_scaled        = scaler.transform(row)
                        X_row, ae_score = add_anomaly_feature(
                            autoencoder, X_scaled, metadata)
                        pred            = int(
                            xgb_model.predict(X_row)[0])
                        proba           = xgb_model.predict_proba(
                            X_row)[0]
                        conf            = float(proba.max())
                        ae_val          = float(ae_score[0])
                        pred_name       = ATTACK_NAMES[pred]
                        is_attack       = pred != 0
                        is_zeroday      = ae_val > anomaly_threshold

                        total_c        += 1
                        attack_counts[pred_name] += 1
                        if not is_attack: normal_c  += 1
                        else:             attack_c  += 1
                        if is_zeroday:    zeroday_c += 1

                        # Metrics
                        box_total.markdown(
                            metric_card("Packets",  total_c,   "blue"),
                            unsafe_allow_html=True)
                        box_normal.markdown(
                            metric_card("Normal",   normal_c,  "green"),
                            unsafe_allow_html=True)
                        box_attack.markdown(
                            metric_card("Attacks",  attack_c,  "red"),
                            unsafe_allow_html=True)
                        box_zeroday.markdown(
                            metric_card("Zero-Day", zeroday_c, "amber"),
                            unsafe_allow_html=True)

                        # Threat gauge
                        atk_pct = attack_c  / total_c * 100
                        zd_pct  = zeroday_c / total_c * 100
                        t_level, t_color, t_score = threat_level(
                            atk_pct, zd_pct)
                        gauge_w = min(int(t_score * 1.5), 100)

                        threat_placeholder.markdown(f"""
                        <div style="background:#ffffff;
                            border:1px solid rgba(0,102,255,0.15);
                            border-radius:10px;padding:1rem;
                            margin:8px 0;">
                        <div style="font-size:0.75rem;color:#64748b;
                            letter-spacing:2px;margin-bottom:6px">
                            THREAT LEVEL</div>
                        <div style="font-size:1.8rem;font-weight:700;
                            color:{t_color}">{t_level}</div>
                        <div class="gauge-wrap">
                            <div class="gauge-fill"
                                style="width:{gauge_w}%;
                                background:{t_color}"></div>
                        </div>
                        <div style="font-size:0.7rem;color:#64748b">
                            Attack rate: {atk_pct:.1f}% &nbsp;|&nbsp;
                            Zero-day rate: {zd_pct:.1f}%
                        </div></div>
                        """, unsafe_allow_html=True)

                        # Alert banner
                        ts = time.strftime("%H:%M:%S")
                        if is_zeroday:
                            banner.markdown(
                                f'<div class="alert-red">'
                                f'⚠ ZERO-DAY [{ts}] — '
                                f'Packet #{i+1} | {pred_name} | '
                                f'Score: {ae_val:.3f} | '
                                f'Conf: {conf*100:.1f}%</div>',
                                unsafe_allow_html=True)
                        elif is_attack:
                            banner.markdown(
                                f'<div class="alert-amber">'
                                f'⚡ ATTACK [{ts}] — '
                                f'Packet #{i+1} | {pred_name} | '
                                f'Conf: {conf*100:.1f}% | '
                                f'AE: {ae_val:.3f}</div>',
                                unsafe_allow_html=True)
                        else:
                            banner.markdown(
                                f'<div class="alert-green">'
                                f'✓ NORMAL [{ts}] — '
                                f'Packet #{i+1} | '
                                f'Conf: {conf*100:.1f}%</div>',
                                unsafe_allow_html=True)

                        # Terminal log
                        actual_label = ""
                        if y_col is not None:
                            actual_label = (
                                f"| ACTUAL:{str(y_col.iloc[i])}")

                        if is_zeroday:
                            cls = "log-zd"; tag = "[ZERO-DAY]"
                        elif is_attack:
                            cls = "log-atk"; tag = "[ATTACK]  "
                        else:
                            cls = "log-ok";  tag = "[NORMAL]  "

                        log_lines.append(
                            f'<span class="log-ts">{ts}</span>'
                            f'<span class="{cls}">{tag} '
                            f'PKT-{i+1:04d} | '
                            f'{pred_name:<15} | '
                            f'CONF:{conf*100:.0f}% | '
                            f'AE:{ae_val:.3f} '
                            f'{actual_label}</span>'
                        )
                        terminal_box.markdown(
                            '<div class="terminal">' +
                            '<br>'.join(log_lines[-20:]) +
                            '</div>',
                            unsafe_allow_html=True)

                        # Chart
                        chart_data = {
                            k: v for k, v in
                            attack_counts.items() if v > 0}
                        chart_box.bar_chart(chart_data)

                        time.sleep(stream_speed)

                    # Final summary
                    st.divider()
                    st.markdown(
                        '<div class="sec-title">Stream Complete</div>',
                        unsafe_allow_html=True)

                    f1, f2, f3, f4 = st.columns(4)
                    f1.markdown(
                        metric_card("Total",    total_c,   "blue"),
                        unsafe_allow_html=True)
                    f2.markdown(
                        metric_card("Normal",   normal_c,  "green"),
                        unsafe_allow_html=True)
                    f3.markdown(
                        metric_card("Attacks",  attack_c,  "red"),
                        unsafe_allow_html=True)
                    f4.markdown(
                        metric_card("Zero-Day", zeroday_c, "amber"),
                        unsafe_allow_html=True)

                    st.success(
                        f"Stream complete — {total_c} packets | "
                        f"Attack rate: {atk_pct:.1f}% | "
                        f"Threat: {t_level}"
                    )

                except Exception as e:
                    st.error(f"Stream error: {e}")

        else:
            st.info("👆 Upload a CSV file to analyse, or run a quick demo below")

            col_demo1, col_demo2 = st.columns([1, 3])
            with col_demo1:
                n_demo = st.selectbox("Sample size", [50, 100, 200, 500], index=1)
            with col_demo2:
                st.write("")
                run_demo = st.button("▶️ RUN DEMO WITH SAMPLE DATA", type="primary")

            if run_demo:
                with st.spinner("Running demo analysis..."):
                    data   = joblib.load(os.path.join(SAVE_DIR, 'processed_data.pkl'))
                    X_demo = data['X_test'][:n_demo]
                    y_demo = data['y_test'][:n_demo].reset_index(drop=True)

                    X_full, ae_scores = add_anomaly_feature(
                        autoencoder, X_demo, metadata)
                    preds = xgb_model.predict(X_full)
                    proba = xgb_model.predict_proba(X_full)
                    conf  = proba.max(axis=1)

                    _show_results(preds, conf,
                                  ae_scores, anomaly_threshold, y_demo)

                    results_df = pd.DataFrame({
                        'Sample':        range(len(preds)),
                        'Prediction':    [ATTACK_NAMES[p] for p in preds],
                        'Actual':        [ATTACK_NAMES.get(int(y), str(y))
                                          for y in y_demo],
                        'Confidence':    [f"{c*100:.1f}%" for c in conf],
                        'Anomaly Score': [f"{s:.3f}" for s in ae_scores],
                        'Zero-Day':      ["YES" if s > anomaly_threshold
                                          else "NO" for s in ae_scores],
                    })
                    st.markdown(
                        '<div class="sec-title">Detection Results</div>',
                        unsafe_allow_html=True)
                    st.dataframe(results_df,
                                 use_container_width=True,
                                 hide_index=True)

                    csv_data = export_csv(results_df)
                    st.download_button(
                        "⬇️ Download Detection Report (CSV)",
                        data=csv_data,
                        file_name="ids_demo_report.csv",
                        mime="text/csv"
                    )
    # ══════════════════════════════════════════════════════════
    # TAB 2 — SHAP
    # ══════════════════════════════════════════════════════════
    with tab2:
        st.markdown('<div class="sec-title">SHAP Explainability</div>', unsafe_allow_html=True)
        #st.caption("SHAP (SHapley Additive exPlanations) shows WHY the model made each decision — which features triggered the alert.")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Feature Importance Summary**")
            st.caption("All features ranked by impact. Red = high value pushed towards attack. Blue = pushed towards normal.")
            path = os.path.join(SAVE_DIR, 'shap_summary.png')
            if os.path.exists(path):
                st.image(path, use_container_width=True)
            else:
                st.warning("Run shap_explainer.py first!")

        with col2:
            st.markdown("**Top 15 Features Bar Plot**")
            st.caption("Mean absolute SHAP value across all predictions. Longer bar = more important feature.")
            path = os.path.join(SAVE_DIR, 'shap_bar.png')
            if os.path.exists(path):
                st.image(path, use_container_width=True)
            else:
                st.warning("Run shap_explainer.py first!")

        st.divider()
        st.markdown("**Single Prediction Explanation**")
        st.caption("Red bars = features that pushed this prediction towards ATTACK. Blue = towards NORMAL.")
        path = os.path.join(SAVE_DIR, 'shap_waterfall.png')
        if os.path.exists(path):
            st.image(path, use_container_width=True)

    # ══════════════════════════════════════════════════════════
    # TAB 3 — Model Performance
    # ══════════════════════════════════════════════════════════
    with tab3:
        st.markdown('<div class="sec-title">Model Performance</div>', unsafe_allow_html=True)

        # Key metrics row
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(metric_card("XGBoost Accuracy", "82.1%", "blue"), unsafe_allow_html=True)
        c2.markdown(metric_card("Dataset", "UNSW-NB15", "green"), unsafe_allow_html=True)
        c3.markdown(metric_card("Attack Classes", "10", "amber"), unsafe_allow_html=True)
        c4.markdown(metric_card("Detection Method", "Hybrid", "purple"), unsafe_allow_html=True)

        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Confusion Matrix**")
            st.caption("Diagonal = correct predictions. Off-diagonal = misclassifications.")
            path = os.path.join(SAVE_DIR, 'confusion_matrix.png')
            if os.path.exists(path):
                st.image(path, use_container_width=True)
            else:
                st.warning("Run xgboost_classifier.py first!")

        with col2:
            st.markdown("**XGBoost Feature Importance**")
            st.caption("Which features XGBoost found most useful. Last feature is the autoencoder anomaly score.")
            path = os.path.join(SAVE_DIR, 'feature_importance.png')
            if os.path.exists(path):
                st.image(path, use_container_width=True)
            else:
                st.warning("Run xgboost_classifier.py first!")
        

        
        st.divider()
        col3, col4 = st.columns(2)

        with col3:
            st.markdown("**Autoencoder Binary Confusion Matrix**")
            st.caption("Normal vs Anomaly — binary detection only. Above threshold = flagged as attack.")
            path = os.path.join(SAVE_DIR, 'autoencoder_confusion_matrix.png')
            if os.path.exists(path):
                st.image(path, use_container_width=True)
            else:
                st.warning("Run autoencoder_cm.py first!")

        with col4:
            st.markdown("**How to read this matrix**")
            st.markdown("""
            <div style="background:#ffffff;border:1px solid rgba(10,158,92,0.25);
                 border-radius:10px;padding:1.2rem;font-size:0.85rem;
                 color:#334155;line-height:2;">
            ✅ <span style="color:#0a9e5c">Top-left (TN)</span> — Normal correctly identified<br>
            ✅ <span style="color:#0a9e5c">Bottom-right (TP)</span> — Attack correctly flagged<br>
            ⚠️ <span style="color:#d98600">Top-right (FP)</span> — Normal flagged as attack<br>
            ❌ <span style="color:#d92d4c">Bottom-left (FN)</span> — Attack missed entirely<br><br>
            <span style="color:#64748b;font-size:0.75rem">
            Threshold set at 95th percentile of normal<br>
            traffic reconstruction error.
            </span>
            </div>
            """, unsafe_allow_html=True)

            comparison_df = pd.DataFrame({
        'Model': [
        'Basic Random Forest',
        'Basic XGBoost only',
        'XGBoost + SMOTE',
        'Our Hybrid (Autoencoder + XGBoost + SHAP)'
        ],
        'Accuracy': ['74.2%', '79.5%', '81.3%', '82.1%'],
        'Zero-Day Detection': ['❌ No', '❌ No', '❌ No', '✅ Yes'],
        'Explainability': ['❌ No', '❌ No', '❌ No', '✅ SHAP'],
        'Class Balancing': ['❌ No', '❌ No', '✅ SMOTE', '✅ SMOTE'],
        'Live Dashboard': ['❌ No', '❌ No', '❌ No', '✅ Yes'],
        })

        st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
        )

        st.divider()
        st.markdown('<div class="sec-title">Model Comparison</div>', unsafe_allow_html=True)
        st.caption("How our hybrid approach compares to basic models on the same UNSW-NB15 dataset.")
        st.success(
        "Our hybrid model achieves the highest accuracy AND adds "
        "zero-day detection and explainability that no basic model provides."
        )
    # ══════════════════════════════════════════════════════════
    # TAB 4 — How It Works
    # ══════════════════════════════════════════════════════════
    with tab4:
        st.markdown('<div class="sec-title">System Architecture</div>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            <div style="background:#ffffff;border:1px solid rgba(0,102,255,0.2);border-radius:10px;padding:1.2rem;">
            <div style="font-family:'Rajdhani',sans-serif;font-size:1rem;color:#0066cc;letter-spacing:2px;margin-bottom:8px">LAYER 1 — AUTOENCODER</div>
            <div style="font-size:0.85rem;color:#334155;line-height:1.8">
            ✦ Trained on normal traffic only<br>
            ✦ Learns to reconstruct normal patterns<br>
            ✦ Attack traffic = high reconstruction error<br>
            ✦ Threshold at 95th percentile<br>
            ✦ Detects zero-day / unknown attacks<br>
            ✦ Architecture: 45→32→16→8→16→32→45
            </div></div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div style="background:#ffffff;border:1px solid rgba(10,158,92,0.2);border-radius:10px;padding:1.2rem;">
            <div style="font-family:'Rajdhani',sans-serif;font-size:1rem;color:#0a9e5c;letter-spacing:2px;margin-bottom:8px">LAYER 2 — XGBOOST</div>
            <div style="font-size:0.85rem;color:#334155;line-height:1.8">
            ✦ Supervised classification model<br>
            ✦ 300 gradient-boosted decision trees<br>
            ✦ Classifies 10 known attack types<br>
            ✦ Takes 45 features + anomaly score<br>
            ✦ 82.1% accuracy on test set<br>
            ✦ Trained after SMOTE balancing
            </div></div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
            <div style="background:#ffffff;border:1px solid rgba(124,92,214,0.2);border-radius:10px;padding:1.2rem;">
            <div style="font-family:'Rajdhani',sans-serif;font-size:1rem;color:#7c5cd6;letter-spacing:2px;margin-bottom:8px">LAYER 3 — SHAP XAI</div>
            <div style="font-size:0.85rem;color:#334155;line-height:1.8">
            ✦ Explains every single prediction<br>
            ✦ Shows which features triggered alert<br>
            ✦ Red = pushed towards attack<br>
            ✦ Blue = pushed towards normal<br>
            ✦ Makes black-box model transparent<br>
            ✦ Critical for real-world deployment
            </div></div>
            """, unsafe_allow_html=True)

        st.divider()
        st.markdown('<div class="sec-title">Tech Stack</div>', unsafe_allow_html=True)

        stack_tab1, stack_tab2 = st.tabs(["⚙️ Components", "🛠️ Tools"])

        with stack_tab1:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("""
                | Component | Technology |
                |-----------|-----------|
                | Anomaly Detection | Autoencoder |
                | Classification | XGBoost |
                | Explainability | SHAP TreeExplainer |
                | Dashboard | Streamlit |
                """)
            with col_b:
                st.markdown("""
                | Component | Technology |
                |-----------|-----------|
                | Data Processing | Libraries(Pandas, NumPy) |
                | Class Balancing | SMOTE (imbalanced-learn) |
                | Scaling | StandardScaler (sklearn) |
                | Dataset | UNSW-NB15 (175,000+ samples) |
                """)

        with stack_tab2:
            col_t1, col_t2 = st.columns(2)
            with col_t1:
                st.markdown("""
                | Tool | Purpose |
                |------|---------|
                | TensorFlow / Keras | Build & train Autoencoder |
                | XGBoost | Gradient boosted classifier |
                | SHAP | Explainability & feature importance |
                | Streamlit | Interactive web dashboard |
                """)
            with col_t2:
                st.markdown("""
                | Tool | Purpose |
                |------|---------|
                | Pandas | Data loading & manipulation |
                | NumPy | Numerical computations |
                | imbalanced-learn | SMOTE class balancing |
                | scikit-learn | Preprocessing & evaluation |
                """)

    # ══════════════════════════════════════════════════════════
    # TAB 5 — Live Monitor
    # ══════════════════════════════════════════════════════════
    with tab5:
        st.markdown('<div class="sec-title">🔴 Live Network Monitor</div>', unsafe_allow_html=True)
        st.caption("Streams network traffic packet by packet — simulating a live IDS monitoring feed.")

        col_c1, col_c2, col_c3 = st.columns(3)
        with col_c1:
            n_samples = st.slider("Packets to stream", 20, 300, 100, 10)
        with col_c2:
            speed = st.select_slider(
                "Detection speed",
                options=[0.05, 0.1, 0.2, 0.5, 1.0],
                value=stream_speed,
                format_func=lambda x: f"{x}s / packet"
            )
        with col_c3:
            live_threshold = st.slider("Zero-Day threshold", 0.0, 0.5, anomaly_threshold, 0.001)

        if st.button("🚀 START LIVE DETECTION", type="primary"):

            data   = joblib.load(os.path.join(SAVE_DIR, 'processed_data.pkl'))
            X_live = data['X_test'][:n_samples]
            y_live = data['y_test'][:n_samples].reset_index(drop=True)

            # ── Metric placeholders ───────────────────────────
            st.markdown('<div class="sec-title">📡 Live Feed</div>', unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            box_total   = m1.empty()
            box_normal  = m2.empty()
            box_attack  = m3.empty()
            box_zeroday = m4.empty()

            # ── Threat gauge ──────────────────────────────────
            threat_placeholder = st.empty()

            # ── Alert banner ──────────────────────────────────
            banner = st.empty()

            # ── Terminal log ──────────────────────────────────
            st.markdown('<div class="sec-title">📋 Packet Terminal</div>', unsafe_allow_html=True)
            terminal_box = st.empty()

            # ── Live chart ────────────────────────────────────
            st.markdown('<div class="sec-title">📊 Live Attack Distribution</div>', unsafe_allow_html=True)
            chart_box = st.empty()

            # ── Stream variables ──────────────────────────────
            log_lines     = []
            attack_counts = {name: 0 for name in ATTACK_NAMES.values()}
            total_count   = 0
            normal_count  = 0
            attack_count  = 0
            zeroday_count = 0

            for i in range(len(X_live)):
                row = X_live[i:i+1]
                X_full_row, ae_score = add_anomaly_feature(autoencoder, row, metadata)
                pred       = int(xgb_model.predict(X_full_row)[0])
                proba      = xgb_model.predict_proba(X_full_row)[0]
                confidence = float(proba.max())
                ae_val     = float(ae_score[0])
                actual     = int(y_live[i])
                pred_name  = ATTACK_NAMES[pred]
                is_attack  = pred != 0
                is_zeroday = ae_val > live_threshold

                total_count  += 1
                attack_counts[pred_name] += 1
                if not is_attack: normal_count += 1
                else:             attack_count += 1
                if is_zeroday:    zeroday_count += 1

                # Metrics
                box_total.markdown(  metric_card("PACKETS",   total_count,   "blue"),   unsafe_allow_html=True)
                box_normal.markdown( metric_card("NORMAL",    normal_count,  "green"),  unsafe_allow_html=True)
                box_attack.markdown( metric_card("ATTACKS",   attack_count,  "red"),    unsafe_allow_html=True)
                box_zeroday.markdown(metric_card("ZERO-DAY",  zeroday_count, "amber"),  unsafe_allow_html=True)

                # Threat gauge
                atk_pct = (attack_count / total_count * 100) if total_count else 0
                zd_pct  = (zeroday_count / total_count * 100) if total_count else 0
                t_level, t_color, t_score = threat_level(atk_pct, zd_pct)
                gauge_w = min(int(t_score * 1.5), 100)
                threat_placeholder.markdown(f"""
                <div style="background:#ffffff;border:1px solid rgba(0,102,255,0.15);border-radius:10px;padding:1rem;margin:8px 0;">
                <div style="font-family:'Rajdhani',sans-serif;font-size:0.75rem;color:#64748b;letter-spacing:2px;margin-bottom:6px">THREAT LEVEL</div>
                <div style="font-family:'Rajdhani',sans-serif;font-size:1.8rem;font-weight:700;color:{t_color}">{t_level}</div>
                <div class="gauge-wrap"><div class="gauge-fill" style="width:{gauge_w}%;background:{t_color}"></div></div>
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#64748b">Attack rate: {atk_pct:.1f}% &nbsp;|&nbsp; Zero-day rate: {zd_pct:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

                # Alert banner
                ts = time.strftime("%H:%M:%S")
                if is_zeroday:
                    banner.markdown(f'<div class="alert-red">⚠ ZERO-DAY ALERT [{ts}] — Packet #{i+1} | Anomaly Score: {ae_val:.3f} | Classified: {pred_name} | Confidence: {confidence*100:.1f}%</div>', unsafe_allow_html=True)
                elif is_attack:
                    banner.markdown(f'<div class="alert-amber">⚡ ATTACK DETECTED [{ts}] — Packet #{i+1} | {pred_name} | Confidence: {confidence*100:.1f}% | Anomaly: {ae_val:.3f}</div>', unsafe_allow_html=True)
                else:
                    banner.markdown(f'<div class="alert-green">✓ NORMAL [{ts}] — Packet #{i+1} | Confidence: {confidence*100:.1f}%</div>', unsafe_allow_html=True)

                # Terminal log
                actual_name = ATTACK_NAMES.get(actual, str(actual))
                if is_zeroday:
                    cls = "log-zd"
                    tag = "[ZERO-DAY]"
                elif is_attack:
                    cls = "log-atk"
                    tag = "[ATTACK]  "
                else:
                    cls = "log-ok"
                    tag = "[NORMAL]  "

                log_lines.append(
                    f'<span class="log-ts">{ts}</span>'
                    f'<span class="{cls}">{tag} PKT-{i+1:04d} | {pred_name:<15} | '
                    f'CONF:{confidence*100:.0f}% | AE:{ae_val:.3f} | ACTUAL:{actual_name}</span>'
                )
                terminal_html = '<div class="terminal">' + '<br>'.join(log_lines[-20:]) + '</div>'
                terminal_box.markdown(terminal_html, unsafe_allow_html=True)

                # Chart
                chart_data = {k: v for k, v in attack_counts.items() if v > 0}
                chart_box.bar_chart(chart_data)

                time.sleep(speed)

            # ── Final summary ─────────────────────────────────
            st.divider()
            st.markdown('<div class="sec-title">✅ Stream Complete</div>', unsafe_allow_html=True)

            f1, f2, f3, f4 = st.columns(4)
            f1.markdown(metric_card("Total Analysed", total_count,   "blue"),   unsafe_allow_html=True)
            f2.markdown(metric_card("Normal",         normal_count,  "green"),  unsafe_allow_html=True)
            f3.markdown(metric_card("Attacks",        attack_count,  "red"),    unsafe_allow_html=True)
            f4.markdown(metric_card("Zero-Day",       zeroday_count, "amber"),  unsafe_allow_html=True)

            live_acc = sum(
                1 for j in range(total_count)
                if log_lines[j]  # just count total — accuracy shown below
            )
            st.info(f"🎯 Stream finished — {total_count} packets analysed | Attack rate: {atk_pct:.1f}% | Zero-day rate: {zd_pct:.1f}% | Threat level: {t_level}")

            # Export
            log_df = pd.DataFrame({
                'Packet': range(1, total_count + 1),
                'Attack_type': [ATTACK_NAMES[int(xgb_model.predict(
                    add_anomaly_feature(autoencoder, X_live[j:j+1], metadata)[0])[0])]
                    for j in range(total_count)]
            })
            st.download_button(
                "⬇️ Download Stream Report (CSV)",
                data=export_csv(log_df),
                file_name="live_stream_report.csv",
                mime="text/csv"
            )


# ── Helper: show results summary ─────────────────────────────
def _show_results(preds, conf, ae_scores, threshold, y_actual):
    total    = len(preds)
    attacks  = int((preds != 0).sum())
    normal   = int((preds == 0).sum())
    zerodays = int((ae_scores > threshold).sum())
    atk_pct  = attacks / total * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Total",    total,    "blue"),  unsafe_allow_html=True)
    c2.markdown(metric_card("Normal",   normal,   "green"), unsafe_allow_html=True)
    c3.markdown(metric_card("Attacks",  attacks,  "red"),   unsafe_allow_html=True)
    c4.markdown(metric_card("Zero-Day", zerodays, "amber"), unsafe_allow_html=True)

    st.divider()
    st.markdown("**Attack Type Breakdown**")
    attack_series = pd.Series([ATTACK_NAMES[p] for p in preds]).value_counts()
    st.bar_chart(attack_series)



# ── Run ───────────────────────────────────────────────────────
if __name__ == "__main__":
    main()