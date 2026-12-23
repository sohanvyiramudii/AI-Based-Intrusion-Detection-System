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
TRUE_CLASS = 6   # 1 = DoS. Change to 6 for Shellcode

ae = load_model(os.path.join(M, "autoencoder.h5"), compile=False)
meta = joblib.load(os.path.join(M, "autoencoder_metadata.pkl"))
clf = joblib.load(os.path.join(M, "xgboost_model.pkl"))
d = joblib.load(os.path.join(M, "processed_data.pkl"))
X = d["X_test"].astype(np.float32)
y = d["y_test"]
feat_names = list(d["feature_names"]) + ["ae_score"]

MSE_MIN, MSE_MAX = meta["mse_min"], meta["mse_max"]
THR_NORM = (meta["threshold"] - MSE_MIN) / (MSE_MAX - MSE_MIN)

rec = ae.predict(X, verbose=0)
mse = np.mean((X - rec) ** 2, axis=1)
ae_sc = (mse - MSE_MIN) / (MSE_MAX - MSE_MIN)
X_in = np.column_stack([X, ae_sc])          # 43 inputs

pred = clf.predict(X_in)
mis = np.where((y == TRUE_CLASS) & (pred != TRUE_CLASS))[0]
print(f"Misclassified {CLASS_NAMES[TRUE_CLASS]} samples: {len(mis)} of {(y == TRUE_CLASS).sum()}")

i = int(mis[0])
pc = int(pred[i])
print(f"Sample {i}: true = {CLASS_NAMES[TRUE_CLASS]}, predicted = {CLASS_NAMES[pc]}")
print(f"AE score = {ae_sc[i]:.4f} | normalized threshold = {THR_NORM:.4f} | AE flagged: {ae_sc[i] > THR_NORM}")

expl = shap.TreeExplainer(clf)
sv = expl.shap_values(X_in[i:i + 1])
if isinstance(sv, list):                      # older shap: list of (1, F) per class
    sv_pred, sv_true = sv[pc][0], sv[TRUE_CLASS][0]
else:                                         # newer shap: (1, F, C)
    sv_pred, sv_true = sv[0, :, pc], sv[0, :, TRUE_CLASS]
ev = np.array(expl.expected_value).ravel()

for tag, vals, c in (("pred", sv_pred, pc), ("true", sv_true, TRUE_CLASS)):
    top = np.argsort(-np.abs(vals))[:5]
    print(f"\nTop 5 features for class {CLASS_NAMES[c]} ({tag}):")
    for j in top:
        print(f"  {feat_names[j]:<20} value = {X_in[i, j]:.3f}   SHAP = {vals[j]:+.3f}")
    e = shap.Explanation(values=vals, base_values=ev[c], data=X_in[i], feature_names=feat_names)
    shap.plots.waterfall(e, max_display=12, show=False)
    plt.title(f"Local SHAP for class {CLASS_NAMES[c]} (true = {CLASS_NAMES[TRUE_CLASS]}, predicted = {CLASS_NAMES[pc]})", fontsize=9)
    plt.savefig(f"local_shap_{tag}.png", dpi=300, bbox_inches="tight")
    plt.close()

print("\nSaved: local_shap_pred.png and local_shap_true.png")