# ============================================================
# shap_explainer.py
# Member 4 — XAI Engineer
# Job: Explain WHY the model made each decision
#      SHAP = SHapley Additive exPlanations
#      Makes our black-box model transparent and explainable
# ============================================================

import numpy as np
import shap
import joblib
import os
import matplotlib.pyplot as plt
import tensorflow as tf

# ── Paths ─────────────────────────────────────────────────────
SAVE_DIR = "models/"

# ── Attack names ──────────────────────────────────────────────
ATTACK_NAMES = {
    0: 'Normal',      1: 'DoS',        2: 'Exploits',
    3: 'Fuzzers',     4: 'Generic',    5: 'Reconnaissance',
    6: 'Shellcode',   7: 'Worms',      8: 'Backdoor',
    9: 'Analysis'
}

# ── Step 1: Load everything ───────────────────────────────────
def load_models():
    """
    Loads XGBoost, autoencoder, scaler and test data.
    We need all of these to generate SHAP explanations.
    """
    print("Loading models and data...")

    data        = joblib.load(os.path.join(SAVE_DIR, 'processed_data.pkl'))
    X_test      = data['X_test']
    y_test      = data['y_test']
    xgb_model   = joblib.load(os.path.join(SAVE_DIR, 'xgboost_model.pkl'))
    autoencoder = tf.keras.models.load_model(
                      os.path.join(SAVE_DIR, 'autoencoder.keras'))
    metadata    = joblib.load(
                      os.path.join(SAVE_DIR, 'autoencoder_metadata.pkl'))

    print(f"Test samples loaded: {X_test.shape[0]}")
    print("All models loaded!")
    return X_test, y_test, xgb_model, autoencoder, metadata

# ── Step 2: Add anomaly score ─────────────────────────────────
def add_anomaly_feature(autoencoder, X, metadata):
    """
    Adds autoencoder reconstruction error as extra feature.
    Must match exactly what xgboost_classifier.py did.
    """
    reconstructed = autoencoder.predict(X, verbose=0)
    mse           = np.mean(np.square(X - reconstructed), axis=1)
    mse_min       = metadata['mse_min']
    mse_max       = metadata['mse_max']
    score         = (mse - mse_min) / (mse_max - mse_min + 1e-6)
    score         = np.clip(score, 0, 1)
    return np.column_stack([X, score])

# ── Step 3: Create SHAP Explainer ─────────────────────────────
def create_explainer(xgb_model):
    """
    TreeExplainer works specifically with XGBoost.
    Calculates how much each feature pushed each prediction.
    """
    print("\nCreating SHAP explainer...")
    explainer = shap.TreeExplainer(xgb_model)
    print("SHAP explainer created!")
    return explainer

# ── Step 4: Summary Plot ──────────────────────────────────────
def plot_summary(explainer, X_sample, feature_names):
    """
    SUMMARY PLOT — Most important graph for your report!
    Shows all features ranked by importance.
    Red = high feature value, Blue = low feature value.
    Position shows whether it pushed prediction up or down.
    """
    print("\nGenerating SHAP Summary Plot...")

    shap_values = explainer.shap_values(X_sample)

    plt.figure(figsize=(12, 8))
    if isinstance(shap_values, list):
        shap.summary_plot(
            shap_values[1],
            X_sample,
            feature_names=feature_names,
            show=False,
            plot_size=(12, 8)
        )
    else:
        shap.summary_plot(
            shap_values,
            X_sample,
            feature_names=feature_names,
            show=False,
            plot_size=(12, 8)
        )

    plt.title('SHAP Summary — Feature Impact on Attack Detection')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'shap_summary.png'),
                bbox_inches='tight', dpi=150)
    print("Saved: models/shap_summary.png")
    plt.show()
    return shap_values

# ── Step 5: Bar Plot ──────────────────────────────────────────
def plot_bar(explainer, X_sample, feature_names):
    """
    BAR PLOT — Mean importance across all attack classes.
    Longer bar = more important feature.
    """
    print("\nGenerating SHAP Bar Plot...")

    shap_values   = explainer.shap_values(X_sample)
    feature_names = list(feature_names)

    # shap_values shape is (samples, features, classes) or list of classes
    if isinstance(shap_values, list):
        # list of arrays — one per class
        stacked  = np.array([np.abs(sv) for sv in shap_values])
        mean_abs = stacked.mean(axis=0).mean(axis=0)
    else:
        sv = np.array(shap_values)
        if sv.ndim == 3:
            # shape (samples, features, classes)
            mean_abs = np.abs(sv).mean(axis=0).mean(axis=1)
        else:
            # shape (samples, features)
            mean_abs = np.abs(sv).mean(axis=0)

    # Force to plain 1D python list
    mean_abs_list = np.array(mean_abs).flatten().tolist()
    top_n         = min(15, len(mean_abs_list))
    sorted_idx    = sorted(range(len(mean_abs_list)),
                           key=lambda i: mean_abs_list[i])[-top_n:]
    sorted_vals   = [mean_abs_list[i] for i in sorted_idx]
    sorted_names  = [feature_names[i] for i in sorted_idx]

    plt.figure(figsize=(10, 6))
    plt.barh(range(top_n), sorted_vals, color='steelblue')
    plt.yticks(range(top_n), sorted_names)
    plt.xlabel('Mean |SHAP Value|')
    plt.title('Top 15 Most Important Features (SHAP)')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'shap_bar.png'),
                bbox_inches='tight', dpi=150)
    print("Saved: models/shap_bar.png")
    plt.show()

# ── Step 6: Single Prediction Explanation ─────────────────────
def explain_single(explainer, X_sample, feature_names, index=0):
    """
    Explains ONE specific prediction.
    Red bars = pushed towards attack
    Blue bars = pushed towards normal
    """
    print(f"\nExplaining single prediction (sample {index})...")

    shap_values   = explainer.shap_values(X_sample[index:index+1])
    feature_names = list(feature_names)

    if isinstance(shap_values, list):
        # list of classes — each shape (1, features)
        class_sums = [float(np.abs(np.array(sv)).sum())
                      for sv in shap_values]
        best_class = int(np.argmax(class_sums))
        sv_single  = np.array(shap_values[best_class]).flatten().tolist()
        class_name = ATTACK_NAMES[best_class]
    else:
        sv         = np.array(shap_values)
        if sv.ndim == 3:
            # shape (1, features, classes) — pick highest class
            best_class = int(np.abs(sv[0]).sum(axis=0).argmax())
            sv_single  = sv[0, :, best_class].flatten().tolist()
            class_name = ATTACK_NAMES.get(best_class, str(best_class))
        else:
            sv_single  = sv.flatten().tolist()
            class_name = "Prediction"

    # Get top 15 by absolute value
    top_n      = min(15, len(sv_single))
    abs_vals   = [abs(float(v)) for v in sv_single]
    sorted_idx = sorted(range(len(abs_vals)),
                        key=lambda i: abs_vals[i])[-top_n:]

    top_vals   = [float(sv_single[i]) for i in sorted_idx]
    top_names  = [feature_names[i]    for i in sorted_idx]
    colors     = ['#ff4444' if v > 0 else '#4488ff' for v in top_vals]

    plt.figure(figsize=(10, 6))
    plt.barh(range(top_n), top_vals, color=colors)
    plt.yticks(range(top_n), top_names)
    plt.xlabel('SHAP Value')
    plt.title(f'Why sample {index} = {class_name}\n'
              f'Red = towards attack  |  Blue = towards normal')
    plt.axvline(x=0, color='black', linewidth=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'shap_waterfall.png'),
                bbox_inches='tight', dpi=150)
    print(f"Saved: models/shap_waterfall.png")
    print(f"Sample {index} classified as: {class_name}")
    plt.show()

# ── Step 7: Save explainer ────────────────────────────────────
def save_explainer(explainer):
    """
    Saves SHAP explainer so dashboard.py can load it
    without recalculating every time.
    """
    path = os.path.join(SAVE_DIR, 'shap_explainer.pkl')
    joblib.dump(explainer, path)
    print(f"\nSHAP explainer saved to {path}")

# ── MAIN ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("SHAP EXPLAINER STARTING")
    print("=" * 50)

    # Load everything
    X_test, y_test, xgb_model, autoencoder, metadata = load_models()

    # Add anomaly score
    X_test_full = add_anomaly_feature(autoencoder, X_test, metadata)

    # Use 500 samples
    print("\nSampling 500 rows for SHAP analysis...")
    np.random.seed(42)
    idx      = np.random.choice(len(X_test_full), 500, replace=False)
    X_sample = X_test_full[idx]

    # Load real feature names
    data          = joblib.load(os.path.join(SAVE_DIR, 'processed_data.pkl'))
    feature_names = data.get('feature_names', []) + ['anomaly_score']

    # If length doesn't match fall back to generic names
    feature_info = joblib.load(os.path.join(SAVE_DIR, 'feature_info.pkl'))
    n_features   = feature_info['n_features']
    if len(feature_names) != n_features:
        feature_names = [f"feature_{i}" for i in range(n_features - 1)] \
                        + ['anomaly_score']

    print(f"Using feature names: {feature_names[:5]}...")

    # Create explainer
    explainer = create_explainer(xgb_model)

    # Generate all 3 plots
    plot_summary(explainer, X_sample, feature_names)
    plot_bar(explainer, X_sample, feature_names)
    explain_single(explainer, X_sample, feature_names, index=0)

    # Save
    save_explainer(explainer)

    print("\n" + "=" * 50)
    print("SHAP COMPLETE!")
    print("Saved:")
    print("  models/shap_summary.png")
    print("  models/shap_bar.png")
    print("  models/shap_waterfall.png")
    print("  models/shap_explainer.pkl")
    print("=" * 50)