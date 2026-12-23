# ============================================================
# tabnet_classifier.py
# Job: Classify WHAT TYPE of attack it is — using TabNet
#      (deep learning, replaces XGBoost)
#      Uses VAE anomaly score as extra feature, same idea
#      as xgboost_classifier.py used the autoencoder's score
# ============================================================

import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from pytorch_tabnet.tab_model import TabNetClassifier
import torch

from vae import Sampling, VAELossLayer
from tensorflow.keras.models import load_model

# ── Paths ─────────────────────────────────────────────────────
SAVE_DIR = "models/"

# ── Attack names for display (same as v1) ───────────────────────
ATTACK_NAMES = {
    0: 'Normal', 1: 'DoS', 2: 'Exploits', 3: 'Fuzzers', 4: 'Generic',
    5: 'Reconnaissance', 6: 'Shellcode', 7: 'Worms', 8: 'Backdoor', 9: 'Analysis'
}


def load_data():
    print("Loading processed data...")
    data    = joblib.load(os.path.join(SAVE_DIR, 'processed_data.pkl'))
    X_train = data['X_train']
    X_test  = data['X_test']
    y_train = data['y_train']
    y_test  = data['y_test']

    print(f"Train samples: {X_train.shape[0]}")
    print(f"Test samples:  {X_test.shape[0]}")

    # Load VAE instead of autoencoder
    vae = load_model(
        os.path.join(SAVE_DIR, 'vae.keras'),
        custom_objects={'Sampling': Sampling, 'VAELossLayer': VAELossLayer}
    )
    metadata  = joblib.load(os.path.join(SAVE_DIR, 'vae_metadata.pkl'))
    threshold = metadata['threshold']

    print(f"VAE loaded. Threshold: {threshold:.6f}")
    return X_train, X_test, y_train, y_test, vae, threshold, metadata


def add_anomaly_feature(vae, X, metadata):
    """
    Same idea as v1: add the VAE's reconstruction error as an
    extra feature so TabNet can use it to help classify attacks.
    """
    print("Calculating anomaly scores...")

    reconstructed = vae.predict(X, verbose=0)
    mse = np.mean(np.square(X - reconstructed), axis=1)

    mse_min = metadata['mse_min']
    mse_max = metadata['mse_max']
    anomaly_score = (mse - mse_min) / (mse_max - mse_min + 1e-6)
    anomaly_score = np.clip(anomaly_score, 0, 1)

    X_with_score = np.column_stack([X, anomaly_score])
    print(f"Features: {X.shape[1]} original + 1 anomaly score "
          f"= {X_with_score.shape[1]} total")

    return X_with_score


def train_tabnet(X_train, y_train):
    """
    TabNet is a deep learning model built specifically for
    tabular data. It uses sequential attention to decide which
    features matter most at each decision step.

    This version adds:
    - A learning rate scheduler (reduces LR when loss plateaus)
    - Real early stopping with an actual validation split
    """
    print("\nTraining TabNet classifier...")
    print("This will take a while...")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )

    y_tr_arr  = y_tr.values if hasattr(y_tr, 'values') else y_tr
    y_val_arr = y_val.values if hasattr(y_val, 'values') else y_val

    model = TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=4,
        gamma=1.5,
        n_independent=2,
        n_shared=2,
        seed=42,
        verbose=1,
        device_name=device,
        optimizer_params=dict(lr=2e-2),
        scheduler_params={"step_size": 10, "gamma": 0.9},
        scheduler_fn=torch.optim.lr_scheduler.StepLR
    )

    model.fit(
        X_tr, y_tr_arr,
        eval_set=[(X_val, y_val_arr)],
        eval_name=['val'],
        eval_metric=['accuracy'],
        max_epochs=100,
        patience=15,
        batch_size=256,
        virtual_batch_size=128
    )

    print("TabNet training complete!")
    return model


def evaluate(model, X_test, y_test):
    print("\nEvaluating TabNet...")
    y_pred   = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nAccuracy: {accuracy*100:.2f}%")
    print("\nDetailed Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=list(ATTACK_NAMES.values())
    ))
    return y_pred, accuracy


def plot_confusion_matrix(y_test, y_pred, vae, X_test, metadata, threshold):
    print("\nGenerating combined confusion matrix...")

    reconstructed = vae.predict(X_test, verbose=0)
    mse           = np.mean(np.square(X_test - reconstructed), axis=1)
    vae_pred      = (mse > threshold).astype(int)
    y_binary      = (y_test != 0).astype(int)
    cm_vae        = confusion_matrix(y_binary, vae_pred)

    cm_tabnet = confusion_matrix(y_test, y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle('Combined Confusion Matrix — VAE + TabNet',
                 fontsize=16, fontweight='bold', y=1.01)

    sns.heatmap(
        cm_vae, annot=True, fmt='d', cmap='Greens',
        xticklabels=['Predicted Normal', 'Predicted Anomaly'],
        yticklabels=['Actual Normal', 'Actual Attack'],
        ax=axes[0], annot_kws={"size": 14, "weight": "bold"}
    )
    axes[0].set_title('VAE\nBinary Anomaly Detection', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('Actual', fontsize=11)
    axes[0].set_xlabel('Predicted', fontsize=11)

    sns.heatmap(
        cm_tabnet, annot=True, fmt='d', cmap='Purples',
        xticklabels=list(ATTACK_NAMES.values()),
        yticklabels=list(ATTACK_NAMES.values()),
        ax=axes[1], annot_kws={"size": 9}
    )
    axes[1].set_title('TabNet\nMulti-Class Attack Classification', fontsize=13, fontweight='bold')
    axes[1].set_ylabel('Actual Attack Type', fontsize=11)
    axes[1].set_xlabel('Predicted Attack Type', fontsize=11)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].tick_params(axis='y', rotation=0)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'combined_confusion_matrix_v2.png'), dpi=150, bbox_inches='tight')
    print("Saved: models/combined_confusion_matrix_v2.png")
    plt.show()


def plot_feature_importance(model, n_features):
    """
    TabNet has its own built-in feature importance,
    similar to XGBoost's feature_importances_.
    """
    print("\nPlotting feature importance...")
    importance = model.feature_importances_
    top_idx    = np.argsort(importance)[-20:]

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(top_idx)), importance[top_idx])
    plt.title('Top 20 Most Important Features (TabNet)')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'feature_importance_tabnet.png'))
    print("Saved: models/feature_importance_tabnet.png")
    plt.show()


def save_model(model, n_features):
    path = os.path.join(SAVE_DIR, 'tabnet_model.zip')
    model.save_model(os.path.join(SAVE_DIR, 'tabnet_model'))
    print(f"\nTabNet model saved to {path}")

    joblib.dump(
        {'n_features': n_features},
        os.path.join(SAVE_DIR, 'feature_info_tabnet.pkl')
    )
    print("Feature info saved!")


if __name__ == "__main__":
    print("=" * 50)
    print("TABNET TRAINING STARTING")
    print("=" * 50)

    (X_train, X_test,
     y_train, y_test,
     vae, threshold, metadata) = load_data()

    X_train_full = add_anomaly_feature(vae, X_train, metadata)
    X_test_full  = add_anomaly_feature(vae, X_test,  metadata)

    model = train_tabnet(X_train_full, y_train)

    y_pred, accuracy = evaluate(model, X_test_full, y_test)

    plot_confusion_matrix(y_test, y_pred, vae, X_test, metadata, threshold)
    plot_feature_importance(model, X_train_full.shape[1])

    save_model(model, X_train_full.shape[1])

    print("\n" + "=" * 50)
    print("TABNET COMPLETE!")
    print(f"Final Accuracy: {accuracy*100:.2f}%")
    print("models/tabnet_model.zip is ready")
    print("=" * 50)