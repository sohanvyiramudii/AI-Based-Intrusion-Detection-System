# ============================================================
# xgboost_classifier.py
# Member 3 — ML Classification Engineer
# Job: Classify WHAT TYPE of attack it is
#      Uses autoencoder anomaly score as extra feature
# ============================================================

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (classification_report,
                             confusion_matrix,
                             accuracy_score)
import tensorflow as tf
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# ── Paths ─────────────────────────────────────────────────────
SAVE_DIR = "models/"

# ── Attack names for display ──────────────────────────────────
ATTACK_NAMES = {
    0: 'Normal',
    1: 'DoS',
    2: 'Exploits',
    3: 'Fuzzers',
    4: 'Generic',
    5: 'Reconnaissance',
    6: 'Shellcode',
    7: 'Worms',
    8: 'Backdoor',
    9: 'Analysis'
}

# ── Step 1: Load Data ─────────────────────────────────────────
def load_data():
    """
    Loads processed data from data_pipeline.py
    Also loads autoencoder using NEW .keras format
    """
    print("Loading processed data...")
    data    = joblib.load(os.path.join(SAVE_DIR, 'processed_data.pkl'))
    X_train = data['X_train']
    X_test  = data['X_test']
    y_train = data['y_train']
    y_test  = data['y_test']

    print(f"Train samples: {X_train.shape[0]}")
    print(f"Test samples:  {X_test.shape[0]}")

    # Load autoencoder in new .keras format
    autoencoder = tf.keras.models.load_model(
        os.path.join(SAVE_DIR, 'autoencoder.h5'),
        compile=False
    )
    metadata  = joblib.load(
        os.path.join(SAVE_DIR, 'autoencoder_metadata.pkl')
    )
    threshold = metadata['threshold']

    print(f"Autoencoder loaded. Threshold: {threshold:.6f}")
    return X_train, X_test, y_train, y_test, autoencoder, threshold, metadata

# ── Step 2: Add Anomaly Score as Feature ──────────────────────
def add_anomaly_feature(autoencoder, X, metadata):
    """
    This is the KEY connection between autoencoder and XGBoost!
    Autoencoder gives each sample a reconstruction error score.
    We add this as an EXTRA FEATURE to XGBoost.
    High anomaly score = likely attack = helps XGBoost decide.
    """
    print("Calculating anomaly scores...")

    reconstructed = autoencoder.predict(X, verbose=0)
    mse = np.mean(np.square(X - reconstructed), axis=1)

    # Normalize between 0 and 1
    mse_min = metadata['mse_min']
    mse_max = metadata['mse_max']
    anomaly_score = (mse - mse_min) / (mse_max - mse_min + 1e-6)
    anomaly_score = np.clip(anomaly_score, 0, 1)

    # Add as extra column
    X_with_score = np.column_stack([X, anomaly_score])
    print(f"Features: {X.shape[1]} original + 1 anomaly score "
          f"= {X_with_score.shape[1]} total")

    return X_with_score

# ── Step 3: Train XGBoost ─────────────────────────────────────
def train_xgboost(X_train, y_train):
    """
    XGBoost builds many decision trees one after another.
    Each tree fixes mistakes of the previous tree.
    Very fast and accurate for tabular network traffic data.
    """
    print("\nTraining XGBoost classifier...")
    print("This will take 2-3 minutes...")

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='multi:softmax',
        num_class=10,
        random_state=42,
        eval_metric='mlogloss',
        verbosity=1
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train)],
        verbose=100
    )

    print("XGBoost training complete!")
    return model

# ── Step 4: Evaluate ──────────────────────────────────────────
def evaluate(model, X_test, y_test):
    """
    Tests model on data it never saw during training.
    Accuracy, Precision, Recall, F1 — all go in your report!
    """
    print("\nEvaluating XGBoost...")
    y_pred   = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nAccuracy: {accuracy*100:.2f}%")
    print("\nDetailed Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=list(ATTACK_NAMES.values())
    ))
    return y_pred, accuracy

# ── Step 5: Plot Confusion Matrix ─────────────────────────────
# ── Step 5: Plot Combined Confusion Matrix ────────────────────
def plot_confusion_matrix(y_test, y_pred, autoencoder, X_test, metadata, threshold):
    """
    Combined figure: Autoencoder binary CM (left) + XGBoost multi-class CM (right)
    Saved as one image for your report and PPT.
    """
    print("\nGenerating combined confusion matrix...")

    # ── Autoencoder binary CM ──
    reconstructed = autoencoder.predict(X_test, verbose=0)
    mse           = np.mean(np.square(X_test - reconstructed), axis=1)
    ae_pred       = (mse > threshold).astype(int)
    y_binary      = (y_test != 0).astype(int)
    cm_ae         = confusion_matrix(y_binary, ae_pred)

    # ── XGBoost multi-class CM ──
    cm_xgb = confusion_matrix(y_test, y_pred)

    # ── Plot side by side ──
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle('Combined Confusion Matrix — Autoencoder + XGBoost',
                 fontsize=16, fontweight='bold', y=1.01)

    # Left — Autoencoder
    sns.heatmap(
        cm_ae,
        annot=True,
        fmt='d',
        cmap='Greens',
        xticklabels=['Predicted Normal', 'Predicted Anomaly'],
        yticklabels=['Actual Normal', 'Actual Attack'],
        ax=axes[0],
        annot_kws={"size": 14, "weight": "bold"}
    )
    axes[0].set_title('Autoencoder\nBinary Anomaly Detection', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('Actual', fontsize=11)
    axes[0].set_xlabel('Predicted', fontsize=11)

    # Right — XGBoost
    sns.heatmap(
        cm_xgb,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=list(ATTACK_NAMES.values()),
        yticklabels=list(ATTACK_NAMES.values()),
        ax=axes[1],
        annot_kws={"size": 9}
    )
    axes[1].set_title('XGBoost\nMulti-Class Attack Classification', fontsize=13, fontweight='bold')
    axes[1].set_ylabel('Actual Attack Type', fontsize=11)
    axes[1].set_xlabel('Predicted Attack Type', fontsize=11)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].tick_params(axis='y', rotation=0)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'combined_confusion_matrix.png'), dpi=150, bbox_inches='tight')
    print("Saved: models/combined_confusion_matrix.png")
    plt.show()

# ── Step 6: Plot Feature Importance ───────────────────────────
def plot_feature_importance(model):
    """
    Shows which features XGBoost found most useful.
    Last feature = anomaly score from autoencoder.
    If it ranks high = proves autoencoder integration works!
    """
    print("\nPlotting feature importance...")
    importance = model.feature_importances_
    top_idx    = np.argsort(importance)[-20:]

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(top_idx)), importance[top_idx])
    plt.title('Top 20 Most Important Features (XGBoost)')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'feature_importance.png'))
    print("Saved: models/feature_importance.png")
    plt.show()

# ── Step 7: Save Model ────────────────────────────────────────
def save_model(model, n_features):
    """
    Saves trained XGBoost model.
    dashboard.py loads this to make live predictions.
    """
    path = os.path.join(SAVE_DIR, 'xgboost_model.pkl')
    joblib.dump(model, path)
    print(f"\nXGBoost model saved to {path}")

    # Save feature count so dashboard knows input size
    joblib.dump(
        {'n_features': n_features},
        os.path.join(SAVE_DIR, 'feature_info.pkl')
    )
    print("Feature info saved!")

# ── MAIN ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("XGBOOST TRAINING STARTING")
    print("=" * 50)

    # Load everything
    (X_train, X_test,
     y_train, y_test,
     autoencoder,
     threshold,
     metadata) = load_data()

    # Add anomaly score as extra feature
    X_train_full = add_anomaly_feature(autoencoder, X_train, metadata)
    X_test_full  = add_anomaly_feature(autoencoder, X_test,  metadata)

    # Train
    model = train_xgboost(X_train_full, y_train)

    # Evaluate
    y_pred, accuracy = evaluate(model, X_test_full, y_test)

    # Plots
    # Plots — pass autoencoder info for combined CM
    plot_confusion_matrix(y_test, y_pred, autoencoder, X_test, metadata, threshold)

    # Save
    save_model(model, X_train_full.shape[1])

    print("\n" + "=" * 50)
    print("XGBOOST COMPLETE!")
    print(f"Final Accuracy: {accuracy*100:.2f}%")
    print("models/xgboost_model.pkl is ready")
    print("=" * 50)