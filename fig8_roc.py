import numpy as np
import joblib
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.metrics import roc_auc_score, roc_curve
from vae import Sampling, VAELossLayer

tf.keras.utils.set_random_seed(0)

# ---- load test data and models (same as ae_vs_vae.py) ----
data = joblib.load("models/processed_data.pkl")
X_test = np.asarray(data['X_test'])
y_attack = (np.asarray(data['y_test']) != 0).astype(int)

ae = load_model("models/autoencoder.h5", compile=False)
vae = load_model("models/vae.keras",
                 custom_objects={'Sampling': Sampling, 'VAELossLayer': VAELossLayer})

def mse_scores(model):
    recon = model.predict(X_test, verbose=0)
    return np.mean(np.square(X_test - recon), axis=1)

s_ae = mse_scores(ae)
s_vae = mse_scores(vae)

# ---- Isolation Forest and One-Class SVM scores saved by if_ocsvm.py ----
sc = np.load("models/scores_if_svm.npz")
assert np.array_equal(sc["y_attack"], y_attack), "Labels do not match"
s_iso, s_svm = sc["iso"], sc["svm"]

curves = [
    ("Autoencoder", s_ae, "#1f77b4", "-"),
    ("VAE", s_vae, "#d62728", "-"),
    ("Isolation Forest", s_iso, "#2ca02c", "--"),
    ("One-Class SVM (untuned)", s_svm, "#9467bd", "-."),
]

plt.rcParams["font.family"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(5.0, 4.3))
for name, s, color, ls in curves:
    fpr, tpr, _ = roc_curve(y_attack, s)
    auc = roc_auc_score(y_attack, s)
    print(f"{name}: AUC {auc:.3f}")
    ax.plot(fpr, tpr, color=color, ls=ls, lw=1.8, label=f"{name} (AUC = {auc:.3f})")

ax.plot([0, 1], [0, 1], color="grey", lw=1, ls=":", label="Random (AUC = 0.500)")
ax.axvline(0.05, color="black", lw=0.8, ls=":")
ax.text(0.055, 0.03, "5% FPR", fontsize=8)
ax.set_xlabel("False positive rate", fontsize=9)
ax.set_ylabel("True positive rate", fontsize=9)
ax.tick_params(labelsize=8)
ax.legend(loc="lower right", fontsize=8, frameon=True)
ax.grid(alpha=0.25)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
fig.tight_layout()
fig.savefig("Fig8_ROC.pdf")
fig.savefig("Fig8_ROC.png", dpi=300)
print("Saved Fig8_ROC.pdf and Fig8_ROC.png")