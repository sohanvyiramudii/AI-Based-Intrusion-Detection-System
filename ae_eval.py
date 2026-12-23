import joblib, numpy as np
import tensorflow as tf
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import matplotlib.pyplot as plt

data = joblib.load("models/processed_data.pkl")
X_test, y_test, X_normal = data['X_test'], data['y_test'], data['X_normal']
y_bin = (np.asarray(y_test) != 0).astype(int)   # 1 = attack, 0 = Normal
T = 0.671932

# --- Autoencoder ---
ae = tf.keras.models.load_model("models/autoencoder.h5", compile=False)
recon = ae.predict(X_test, batch_size=1024, verbose=0)
ae_score = np.mean((X_test - recon) ** 2, axis=1)

# --- Baselines (fit on Normal only) ---
iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1).fit(X_normal)
iso_score = -iso.score_samples(X_test)

rng = np.random.RandomState(42)
sub = X_normal[rng.choice(len(X_normal), 10000, replace=False)]
ocsvm = OneClassSVM(kernel='rbf', gamma='scale', nu=0.05).fit(sub)
oc_score = -ocsvm.score_samples(X_test)

# --- Metrics ---
def report(name, s, thr=None):
    auc = roc_auc_score(y_bin, s)
    ap = average_precision_score(y_bin, s)
    if thr is None:                      # match 5% FPR on Normal test data
        thr = np.percentile(s[y_bin == 0], 95)
    pred = s > thr
    tpr = pred[y_bin == 1].mean()
    fpr = pred[y_bin == 0].mean()
    print(f"{name:16s} AUC={auc:.3f}  PR-AUC={ap:.3f}  TPR={tpr:.3f}  FPR={fpr:.3f}  thr={thr:.4f}")

print(f"Attack share in test: {y_bin.mean():.3f}")
report("Autoencoder", ae_score, T)                 # paper's fixed threshold
report("AE @5% FPR", ae_score)
report("IsolationForest", iso_score)
report("OneClassSVM", oc_score)

# --- Score scale check ---
print("\nAE raw MSE: min %.4f  max %.4f  mean %.4f" % (ae_score.min(), ae_score.max(), ae_score.mean()))
print("AE MSE on Normal test: median %.4f  95th pct %.4f" % (np.median(ae_score[y_bin==0]), np.percentile(ae_score[y_bin==0], 95)))
print("AE MSE on Attack test: median %.4f  95th pct %.4f" % (np.median(ae_score[y_bin==1]), np.percentile(ae_score[y_bin==1], 95)))
norm_T = (T - ae_score.min()) / (ae_score.max() - ae_score.min())
print("Threshold on min-max scale: %.4f" % norm_T)

# --- ROC plot ---
plt.figure(figsize=(5, 4))
for name, s in [("Autoencoder", ae_score), ("Isolation Forest", iso_score), ("One-Class SVM", oc_score)]:
    f, t, _ = roc_curve(y_bin, s)
    plt.plot(f, t, label=f"{name} (AUC={roc_auc_score(y_bin, s):.2f})")
plt.plot([0, 1], [0, 1], 'k--', lw=0.8)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.legend(); plt.tight_layout()
plt.savefig("models/ae_roc.png", dpi=300)
print("Saved models/ae_roc.png")