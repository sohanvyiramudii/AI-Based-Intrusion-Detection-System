import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost_classifier import load_data, add_anomaly_feature, ATTACK_NAMES

X_train, X_test, y_train, y_test, ae, threshold, metadata = load_data()
X_test_ae = add_anomaly_feature(ae, X_test, metadata)

data = joblib.load("models/processed_data.pkl")
feature_names = list(data.get("feature_names", [])) + ["anomaly_score"]
if len(feature_names) != X_test_ae.shape[1]:
    print("WARNING: feature names do not match, using generic names")
    feature_names = [f"feature_{i}" for i in range(X_test_ae.shape[1] - 1)] + ["anomaly_score"]

model = joblib.load("models/xgboost_model.pkl")
explainer = shap.TreeExplainer(model)

rng = np.random.RandomState(42)
idx = rng.choice(len(X_test_ae), 2000, replace=False)
sv = explainer.shap_values(X_test_ae[idx])

# make shape (samples, features, classes)
if isinstance(sv, list):
    sv = np.stack(sv, axis=2)
sv = np.asarray(sv)
print("SHAP array shape:", sv.shape)

abs_sv = np.abs(sv)
mean_all = abs_sv.mean(axis=(0, 2))            # mean |SHAP| over samples and classes
order = np.argsort(mean_all)[::-1]

print("\nTop 15 features (mean |SHAP| over all classes):")
for r, i in enumerate(order[:15], 1):
    print(f"  {r:2d}. {feature_names[i]:<20s} {mean_all[i]:.3f}")
ai = feature_names.index("anomaly_score")
rank_ai = int(np.where(order == ai)[0][0]) + 1
print(f"\nanomaly_score: rank {rank_ai} of {len(feature_names)}, mean |SHAP| {mean_all[ai]:.3f}")

for cname in ["DoS", "Shellcode"]:
    c = [k for k, v in ATTACK_NAMES.items() if v == cname][0]
    m = abs_sv[:, :, c].mean(axis=0)
    top = np.argsort(m)[::-1][:5]
    print(f"\nTop 5 for {cname}: " + ", ".join(f"{feature_names[i]} ({m[i]:.3f})" for i in top))

# ---- figure ----
top_n = 15
sel = order[:top_n][::-1]
colors = ["#d62728" if feature_names[i] == "anomaly_score" else "#4682B4" for i in sel]
plt.rcParams["font.family"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.barh(range(top_n), mean_all[sel], color=colors)
ax.set_yticks(range(top_n))
ax.set_yticklabels([feature_names[i] for i in sel], fontsize=8.5)
ax.set_xlabel("Mean |SHAP value| (log-odds, averaged over 10 classes)", fontsize=9)
ax.tick_params(axis="x", labelsize=8)
ax.grid(axis="x", alpha=0.25)
if ai in order[:top_n]:
    ax.text(0.98, 0.04, "red = anomaly score", transform=ax.transAxes,
            ha="right", fontsize=8, color="#d62728")
fig.tight_layout()
fig.savefig("Fig4_global_SHAP.pdf")
fig.savefig("Fig4_global_SHAP.png", dpi=300)
print("\nSaved Fig4_global_SHAP.pdf and .png")