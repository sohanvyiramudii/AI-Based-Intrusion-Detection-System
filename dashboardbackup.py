# ============================================================
# dashboard.py
# Member 4 — XAI + Frontend
# Job: Live demo interface for viva
#      Upload traffic → detect attacks → explain with SHAP
# Run with: streamlit run dashboard.py
# ============================================================

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import joblib
import tensorflow as tf
import os

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="AI-Powered IDS",
    page_icon="🛡️",
    layout="wide"
)

# ── Paths ─────────────────────────────────────────────────────
SAVE_DIR = "models/"

# ── Attack names ──────────────────────────────────────────────
ATTACK_NAMES = {
    0: 'Normal',      1: 'DoS',        2: 'Exploits',
    3: 'Fuzzers',     4: 'Generic',    5: 'Reconnaissance',
    6: 'Shellcode',   7: 'Worms',      8: 'Backdoor',
    9: 'Analysis'
}

ATTACK_COLORS = {
    'Normal':          '🟢',
    'DoS':             '🔴',
    'Exploits':        '🔴',
    'Fuzzers':         '🟠',
    'Generic':         '🟠',
    'Reconnaissance':  '🟡',
    'Shellcode':       '🔴',
    'Worms':           '🔴',
    'Backdoor':        '🔴',
    'Analysis':        '🟡'
}

# ── Load models (cached so loads only once) ───────────────────
@st.cache_resource
def load_models():
    """
    @st.cache_resource means models load ONCE
    and stay in memory for the whole session.
    No waiting every time you click something.
    """
    xgb_model   = joblib.load(os.path.join(SAVE_DIR, 'xgboost_model.pkl'))
    autoencoder = tf.keras.models.load_model(
                      os.path.join(SAVE_DIR, 'autoencoder.keras'))
    metadata    = joblib.load(
                      os.path.join(SAVE_DIR, 'autoencoder_metadata.pkl'))
    scaler      = joblib.load(os.path.join(SAVE_DIR, 'scaler.pkl'))
    explainer   = joblib.load(
                      os.path.join(SAVE_DIR, 'shap_explainer.pkl'))
    return xgb_model, autoencoder, metadata, scaler, explainer

# ── Helper: add anomaly score ─────────────────────────────────
def add_anomaly_feature(autoencoder, X, metadata):
    reconstructed = autoencoder.predict(X, verbose=0)
    mse           = np.mean(np.square(X - reconstructed), axis=1)
    mse_min       = metadata['mse_min']
    mse_max       = metadata['mse_max']
    score         = (mse - mse_min) / (mse_max - mse_min + 1e-6)
    score         = np.clip(score, 0, 1)
    return np.column_stack([X, score]), score

# ── Helper: predict ───────────────────────────────────────────
def predict(X_raw, xgb_model, autoencoder, metadata, scaler):
    """
    Full prediction pipeline:
    1. Scale input using same scaler from training
    2. Add anomaly score from autoencoder
    3. XGBoost classifies attack type
    4. Return predictions + anomaly scores
    """
    X_scaled          = scaler.transform(X_raw)
    X_full, ae_scores = add_anomaly_feature(autoencoder, X_scaled, metadata)
    predictions       = xgb_model.predict(X_full)
    probabilities     = xgb_model.predict_proba(X_full)
    confidence        = probabilities.max(axis=1)
    return predictions, confidence, ae_scores, X_full

# ── MAIN DASHBOARD ────────────────────────────────────────────
def main():
    # ── Header ────────────────────────────────────────────────
    st.title("🛡️ AI-Powered Intrusion Detection System")
    st.markdown(
        "**Autoencoder + XGBoost + SHAP** | "
        "Detects known attacks and zero-day threats"
    )
    st.divider()

    # ── Load models ───────────────────────────────────────────
    with st.spinner("Loading models..."):
        xgb_model, autoencoder, metadata, scaler, explainer = load_models()
    st.success("✅ Models loaded!")

    # ── Sidebar ───────────────────────────────────────────────
    st.sidebar.title("⚙️ Settings")
    st.sidebar.markdown("### About")
    st.sidebar.info(
        "This IDS uses a hybrid approach:\n\n"
        "🔵 **Autoencoder** — detects zero-day attacks "
        "by flagging unusual traffic\n\n"
        "🟢 **XGBoost** — classifies known attack types\n\n"
        "🟡 **SHAP** — explains every decision"
    )
    anomaly_threshold = st.sidebar.slider(
        "Anomaly Threshold",
        min_value=0.1,
        max_value=1.0,
        value=0.7,
        step=0.05,
        help="Traffic with anomaly score above this = zero-day alert"
    )

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📁 Upload & Detect",
        "📊 SHAP Explanations",
        "📈 Model Performance",
        "ℹ️ How It Works",
        "🔴 Live Monitor"
    ])

    # ══════════════════════════════════════════════════════════
    # TAB 1 — Upload and Detect
    # ══════════════════════════════════════════════════════════
    with tab1:
        st.header("Upload Network Traffic CSV")
        st.markdown(
            "Upload a CSV file of network traffic. "
            "The system will classify each row as normal or an attack."
        )

        uploaded = st.file_uploader(
            "Choose a CSV file",
            type=['csv'],
            help="CSV must have same features as UNSW-NB15 dataset"
        )

        if uploaded:
            df = pd.read_csv(uploaded)
            st.success(f"Loaded {len(df)} traffic samples")
            st.dataframe(df.head(5), use_container_width=True)

            if st.button("🔍 Analyse Traffic", type="primary"):
                with st.spinner("Analysing traffic..."):
                    try:
                        # Drop label columns if present
                        drop_cols = ['label', 'attack_cat',
                                     'id', 'srcip', 'dstip',
                                     'stime', 'ltime']
                        X = df.drop(
                            columns=[c for c in drop_cols
                                     if c in df.columns],
                            errors='ignore'
                        )

                        # Encode text columns
                        from sklearn.preprocessing import LabelEncoder
                        le = LabelEncoder()
                        for col in ['proto', 'service', 'state']:
                            if col in X.columns:
                                X[col] = le.fit_transform(
                                    X[col].astype(str))

                        X = X.select_dtypes(
                            include=[np.number]).fillna(0)
                        X_arr = X.values

                        # Predict
                        preds, conf, ae_scores, X_full = predict(
                            X_arr, xgb_model,
                            autoencoder, metadata, scaler
                        )

                        # Build results dataframe
                        results = pd.DataFrame({
                            'Sample':        range(len(preds)),
                            'Prediction':    [ATTACK_NAMES[p]
                                              for p in preds],
                            'Confidence':    [f"{c*100:.1f}%"
                                              for c in conf],
                            'Anomaly Score': [f"{s:.3f}"
                                              for s in ae_scores],
                            'Zero-Day Alert':[
                                "⚠️ YES" if s > anomaly_threshold
                                else "✅ NO"
                                for s in ae_scores
                            ]
                        })

                        # ── Summary metrics ───────────────────
                        st.divider()
                        st.subheader("📊 Detection Summary")

                        total    = len(preds)
                        attacks  = int((preds != 0).sum())
                        normal   = int((preds == 0).sum())
                        zerodays = int(
                            (ae_scores > anomaly_threshold).sum())

                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("Total Samples",  total)
                        col2.metric("Normal Traffic", normal)
                        col3.metric("Attacks Detected", attacks,
                                    delta=f"{attacks/total*100:.1f}%")
                        col4.metric("Zero-Day Alerts", zerodays)

                        # ── Attack breakdown ──────────────────
                        st.divider()
                        st.subheader("🎯 Attack Type Breakdown")

                        attack_counts = pd.Series(
                            [ATTACK_NAMES[p] for p in preds]
                        ).value_counts()

                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.bar_chart(attack_counts)
                        with col_b:
                            for name, count in \
                                    attack_counts.items():
                                icon = ATTACK_COLORS.get(name, '⚪')
                                st.write(
                                    f"{icon} **{name}**: {count} "
                                    f"({count/total*100:.1f}%)"
                                )

                        # ── Results table ─────────────────────
                        st.divider()
                        st.subheader("📋 Full Results")
                        st.dataframe(results,
                                     use_container_width=True)

                        # Store for SHAP tab
                        st.session_state['X_full']    = X_full
                        st.session_state['preds']     = preds
                        st.session_state['results']   = results
                        st.session_state['ae_scores'] = ae_scores

                    except Exception as e:
                        st.error(f"Error: {e}")
                        st.info(
                            "Make sure your CSV has the same "
                            "features as UNSW-NB15 dataset"
                        )

        else:
            # Demo mode with sample data
            st.info(
                "👆 Upload a CSV file to analyse, or click below "
                "to run a quick demo with sample data"
            )
            if st.button("▶️ Run Demo with Sample Data"):
                with st.spinner("Running demo..."):
                    data    = joblib.load(
                        os.path.join(SAVE_DIR, 'processed_data.pkl'))
                    X_demo  = data['X_test'][:100]
                    y_demo  = data['y_test'][:100]

                    preds, conf, ae_scores, X_full = predict(
                        X_demo, xgb_model,
                        autoencoder, metadata,
                        joblib.load(os.path.join(SAVE_DIR,'scaler.pkl'))
                    )

                    total   = len(preds)
                    attacks = int((preds != 0).sum())
                    normal  = int((preds == 0).sum())
                    zdays   = int(
                        (ae_scores > anomaly_threshold).sum())

                    st.subheader("📊 Demo Results (100 samples)")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Total",    total)
                    c2.metric("Normal",   normal)
                    c3.metric("Attacks",  attacks)
                    c4.metric("Zero-Day", zdays)

                    attack_counts = pd.Series(
                        [ATTACK_NAMES[p] for p in preds]
                    ).value_counts()
                    st.bar_chart(attack_counts)

                    results = pd.DataFrame({
                        'Sample':     range(total),
                        'Prediction': [ATTACK_NAMES[p] for p in preds],
                        'Actual':     [ATTACK_NAMES.get(int(y), str(y))
                                       for y in y_demo],
                        'Confidence': [f"{c*100:.1f}%" for c in conf],
                        'Anomaly':    [f"{s:.3f}" for s in ae_scores],
                    })
                    st.dataframe(results, use_container_width=True)

                    st.session_state['X_full']    = X_full
                    st.session_state['preds']     = preds
                    st.session_state['results']   = results
                    st.session_state['ae_scores'] = ae_scores

    # ══════════════════════════════════════════════════════════
    # TAB 2 — SHAP Explanations
    # ══════════════════════════════════════════════════════════
    with tab2:
        st.header("🔍 SHAP Explainability")
        st.markdown(
            "SHAP explains **why** the model made each decision. "
            "Each feature's contribution to the prediction is shown."
        )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📊 Feature Importance Summary")
            if os.path.exists(
                    os.path.join(SAVE_DIR, 'shap_summary.png')):
                st.image(os.path.join(SAVE_DIR, 'shap_summary.png'),
                         use_column_width=True)
            else:
                st.warning("Run shap_explainer.py first!")

        with col2:
            st.subheader("📈 Top Features Bar Plot")
            if os.path.exists(
                    os.path.join(SAVE_DIR, 'shap_bar.png')):
                st.image(os.path.join(SAVE_DIR, 'shap_bar.png'),
                         use_column_width=True)
            else:
                st.warning("Run shap_explainer.py first!")

        st.divider()
        st.subheader("🔎 Single Prediction Explanation")

        if os.path.exists(
                os.path.join(SAVE_DIR, 'shap_waterfall.png')):
            st.image(os.path.join(SAVE_DIR, 'shap_waterfall.png'),
                     use_column_width=True)
            st.caption(
                "Red bars push prediction towards attack. "
                "Blue bars push towards normal."
            )
        else:
            st.warning("Run shap_explainer.py first!")

    # ══════════════════════════════════════════════════════════
    # TAB 3 — Model Performance
    # ══════════════════════════════════════════════════════════
    with tab3:
        st.header("📈 Model Performance")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Confusion Matrix")
            if os.path.exists(
                    os.path.join(SAVE_DIR, 'confusion_matrix.png')):
                st.image(
                    os.path.join(SAVE_DIR, 'confusion_matrix.png'),
                    use_column_width=True)
            else:
                st.warning("Run xgboost_classifier.py first!")

        with col2:
            st.subheader("XGBoost Feature Importance")
            if os.path.exists(
                    os.path.join(SAVE_DIR, 'feature_importance.png')):
                st.image(
                    os.path.join(SAVE_DIR, 'feature_importance.png'),
                    use_column_width=True)
            else:
                st.warning("Run xgboost_classifier.py first!")

        st.divider()
        st.subheader("Autoencoder Training")
        if os.path.exists(
                os.path.join(SAVE_DIR, 'autoencoder_training.png')):
            st.image(
                os.path.join(SAVE_DIR, 'autoencoder_training.png'),
                use_column_width=True)
            st.caption(
                "Training loss vs Validation loss. "
                "Both going down = model learning correctly."
            )

        # Metrics summary
        st.divider()
        st.subheader("📊 Key Metrics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("XGBoost Accuracy",   "82.10%")
        col2.metric("Dataset",            "UNSW-NB15")
        col3.metric("Attack Classes",     "10")
        col4.metric("Detection Method",   "Hybrid")

    # ══════════════════════════════════════════════════════════
    # TAB 4 — How It Works
    # ══════════════════════════════════════════════════════════
    with tab4:
        st.header("ℹ️ How This System Works")

        st.markdown("""
        ## 🏗️ System Architecture

        This IDS uses a **hybrid two-layer detection** approach:

        ---

        ### Layer 1 — Autoencoder (Zero-Day Detection)
        - Trained **only on normal traffic**
        - Learns to reconstruct normal network patterns
        - When it sees an attack → high reconstruction error
        - Threshold set at **95th percentile** of normal traffic error
        - Catches **brand new attacks** never seen before

        ---

        ### Layer 2 — XGBoost (Known Attack Classification)
        - Trained on **labelled attack data**
        - Classifies into 10 attack categories
        - Uses autoencoder anomaly score as **extra feature**
        - This connection between layers makes it more accurate

        ---

        ### Layer 3 — SHAP (Explainability)
        - Explains **why** each prediction was made
        - Shows which network features triggered the alert
        - Makes the black-box model **transparent**
        - Critical for real-world security deployment

        ---

        ### 📊 Dataset
        - **UNSW-NB15** — Modern network intrusion dataset
        - 175,000+ samples, 45 features, 10 attack categories
        - SMOTE applied to fix class imbalance

        ---

        ### 🛠️ Tech Stack
        | Component | Technology |
        |---|---|
        | Anomaly Detection | Autoencoder (Keras/TensorFlow) |
        | Classification | XGBoost |
        | Explainability | SHAP |
        | Dashboard | Streamlit |
        | Data Processing | Pandas, Scikit-learn |
        """)

    # ══════════════════════════════════════════════════════════
    # TAB 5 — Live Real-Time Monitor
    # ══════════════════════════════════════════════════════════
    with tab5:
        st.header("🔴 Live Network Monitor")
        st.markdown(
            "Streams network traffic sample by sample — "
            "simulating a live IDS monitoring feed."
        )

        # ── Controls ──────────────────────────────────────────
        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
        with col_ctrl1:
            speed = st.select_slider(
                "Detection Speed",
                options=[0.05, 0.1, 0.2, 0.5, 1.0],
                value=0.2,
                format_func=lambda x: f"{x}s / packet"
            )
        with col_ctrl2:
            n_samples = st.slider(
                "Packets to stream",
                min_value=20,
                max_value=200,
                value=50,
                step=10
            )
        with col_ctrl3:
            alert_threshold = st.slider(
                "Zero-Day Threshold",
                min_value=0.1,
                max_value=1.0,
                value=0.7,
                step=0.05
            )

        st.divider()

        # ── Start button ──────────────────────────────────────
        if st.button("🚀 Start Live Detection", type="primary"):

            # Load test data
            data   = joblib.load(os.path.join(SAVE_DIR, 'processed_data.pkl'))
            X_live = data['X_test'][:n_samples]
            xy_live = data['y_test'][:n_samples].reset_index(drop=True)
            # ── Live metric placeholders ───────────────────────
            st.subheader("📡 Live Feed")
            m1, m2, m3, m4 = st.columns(4)
            total_box   = m1.empty()
            normal_box  = m2.empty()
            attack_box  = m3.empty()
            zeroday_box = m4.empty()

            # ── Alert banner placeholder ───────────────────────
            alert_banner = st.empty()

            # ── Live scrolling log ─────────────────────────────
            st.markdown("**📋 Packet Log**")
            log_box = st.empty()

            # ── Live bar chart ─────────────────────────────────
            st.markdown("**📊 Attack Distribution (live)**")
            chart_box = st.empty()

            # ── Stream loop ───────────────────────────────────
            import time

            log_rows      = []
            attack_counts = {name: 0 for name in ATTACK_NAMES.values()}
            total_count   = 0
            normal_count  = 0
            attack_count  = 0
            zeroday_count = 0

            for i in range(len(X_live)):
                row = X_live[i:i+1]

                # Predict single row
                X_full_row, ae_score = add_anomaly_feature(
                    autoencoder, row, metadata)
                pred       = int(xgb_model.predict(X_full_row)[0])
                proba      = xgb_model.predict_proba(X_full_row)[0]
                confidence = float(proba.max())
                ae_val     = float(ae_score[0])
                actual     = int(y_live[i])
                pred_name  = ATTACK_NAMES[pred]
                is_attack  = pred != 0
                is_zeroday = ae_val > alert_threshold

                # Update counters
                total_count  += 1
                attack_counts[pred_name] += 1
                if not is_attack:
                    normal_count += 1
                else:
                    attack_count += 1
                if is_zeroday:
                    zeroday_count += 1

                # Update metrics
                total_box.metric("📦 Total",       total_count)
                normal_box.metric("✅ Normal",      normal_count)
                attack_box.metric("🚨 Attacks",     attack_count)
                zeroday_box.metric("⚠️ Zero-Day",   zeroday_count)

                # Flash alert banner on attacks
                if is_zeroday:
                    alert_banner.error(
                        f"⚠️ ZERO-DAY ALERT — Packet #{i+1} | "
                        f"Anomaly Score: {ae_val:.3f} | "
                        f"Classified as: {pred_name}"
                    )
                elif is_attack:
                    alert_banner.warning(
                        f"🚨 ATTACK DETECTED — Packet #{i+1} | "
                        f"{pred_name} | "
                        f"Confidence: {confidence*100:.1f}%"
                    )
                else:
                    alert_banner.success(
                        f"✅ Packet #{i+1} — Normal traffic | "
                        f"Confidence: {confidence*100:.1f}%"
                    )

                # Add to scrolling log (keep last 15 rows)
                status = (
                    "⚠️ ZERO-DAY" if is_zeroday
                    else ("🚨 ATTACK" if is_attack else "✅ Normal")
                )
                log_rows.append({
                    '#':            i + 1,
                    'Prediction':   pred_name,
                    'Actual':       ATTACK_NAMES.get(actual, str(actual)),
                    'Confidence':   f"{confidence*100:.1f}%",
                    'Anomaly':      f"{ae_val:.3f}",
                    'Status':       status,
                })
                # Show last 15 rows only — looks like a live scroll
                log_box.dataframe(
                    pd.DataFrame(log_rows[-15:]),
                    use_container_width=True,
                    hide_index=True
                )

                # Update bar chart
                chart_data = {
                    k: v for k, v in attack_counts.items() if v > 0
                }
                chart_box.bar_chart(chart_data)

                time.sleep(speed)

            # ── Final summary ──────────────────────────────────
            st.divider()
            st.success(
                f"✅ Stream complete — {total_count} packets analysed"
            )
            st.subheader("📊 Final Summary")
            fc1, fc2, fc3, fc4 = st.columns(4)
            fc1.metric("Total Packets",   total_count)
            fc2.metric("Normal",          normal_count)
            fc3.metric("Attacks Caught",  attack_count)
            fc4.metric("Zero-Day Alerts", zeroday_count)

            accuracy_live = sum(
                1 for r in log_rows
                if r['Prediction'] == r['Actual']
            ) / total_count * 100
            st.info(f"🎯 Live accuracy on this stream: {accuracy_live:.1f}%")

            # Save results to session for SHAP tab
            st.session_state['live_ran'] = True


# ── Run ───────────────────────────────────────────────────────
if __name__ == "__main__":
    main()