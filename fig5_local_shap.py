import os
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

M = "models"
CLASS_NAMES = ["Normal", "DoS", "Exploits", "Fuzzers", "Generic",
               "Reconnaissance", "Shellcode", "Worms", "Backdoor", "Analysis"]

ae = load_model(os.path.join(M, "autoencoder.h5"), compile=False)
meta = joblib.load(os.path.join(M, "autoencoder_metadata.pkl"))
clf = joblib.load(os.path.join(M, "xgboost_model.pkl"))
d = joblib.load(os.path.join(M, "processed_data.pkl"))
X = d["X_test"].astype(np.float32)
y = np.asarray(d["y_test"])
feat_names = list(d["feature_names"]) + ["anomaly_score"]

MSE_MIN, MSE_MAX = meta["mse_min"], meta["mse_max"]
THR_NORM = (meta["threshold"] - MSE_MIN) / (MSE_MAX - MSE_MIN)

rec = ae.predict(X, verbose=0)
mse = np.mean((X - rec) ** 2, axis=1)
ae_sc = (mse - MSE_MIN) / (MSE_MAX - MSE_MIN)
X_in = np.column_stack([X, ae_sc])           # 43 inputs
pred = clf.predict(X_in)
expl = shap.TreeExplainer(clf)

panels = []   # (letter title, shap values, feature values)
letters = iter("abcd")
for true_c in (1, 6):                        # 1 = DoS, 6 = Shellcode
    mis = np.where((y == true_c) & (pred != true_c))[0]
    i = int(mis[0])                          # first misclassified flow, not hand-picked
    pc = int(pred[i])
    print(f"\n=== {CLASS_NAMES[true_c]} predicted as {CLASS_NAMES[pc]} ===")
    print(f"Misclassified {CLASS_NAMES[true_c]}: {len(mis)} of {(y == true_c).sum()}")
    print(f"Sample {i}: anomaly score {ae_sc[i]:.4f} (normalised threshold {THR_NORM:.4f})")
    sv = expl.shap_values(X_in[i:i + 1])
    if isinstance(sv, list):
        sv_pred, sv_true = sv[pc][0], sv[true_c][0]
    else:
        sv_pred, sv_true = sv[0, :, pc], sv[0, :, true_c]
    for tag, vals, c in (("predicted", sv_pred, pc), ("true", sv_true, true_c)):
        top = np.argsort(-np.abs(vals))[:5]
        print(f"Top 5 for {tag} class {CLASS_NAMES[c]}: " +
              ", ".join(f"{feat_names[j]} {vals[j]:+.3f}" for j in top))
        panels.append((f"({next(letters)}) {CLASS_NAMES[true_c]} flow,\nSHAP for {tag} class: {CLASS_NAMES[c]}",
                       vals, X_in[i]))

plt.rcParams["font.family"] = "DejaVu Sans"
fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.6))
for ax, (title, vals, xv) in zip(axes.ravel(), panels):
    top = np.argsort(-np.abs(vals))[:8][::-1]
    cols = ["#d62728" if vals[j] > 0 else "#1f77b4" for j in top]
    ax.barh(range(8), vals[top], color=cols)
    ax.set_yticks(range(8))
    ax.set_yticklabels([f"{feat_names[j]} = {xv[j]:.2f}" for j in top], fontsize=7.5)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("SHAP value (log-odds)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig("Fig5_local_SHAP.pdf")
fig.savefig("Fig5_local_SHAP.png", dpi=300)
print("\nSaved Fig5_local_SHAP.pdf and .png")