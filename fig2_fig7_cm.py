import numpy as np
import joblib
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix
from vae import Sampling, VAELossLayer

tf.keras.utils.set_random_seed(0)

data = joblib.load("models/processed_data.pkl")
X_test = np.asarray(data["X_test"])
y_attack = (np.asarray(data["y_test"]) != 0).astype(int)

ae = load_model("models/autoencoder.h5", compile=False)
vae = load_model("models/vae.keras",
                 custom_objects={"Sampling": Sampling, "VAELossLayer": VAELossLayer})
T_ae = joblib.load("models/autoencoder_metadata.pkl")["threshold"]
T_vae = joblib.load("models/vae_metadata.pkl")["threshold"]

def mse_scores(model):
    recon = model.predict(X_test, verbose=0)
    return np.mean(np.square(X_test - recon), axis=1)

def draw(model, T, cmap, outname):
    pred = (mse_scores(model) > T).astype(int)
    cm = confusion_matrix(y_attack, pred)
    print(outname, cm.tolist())
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    sns.heatmap(cm, annot=True, fmt=",d", cmap=cmap, cbar=False, ax=ax,
                annot_kws={"fontsize": 12},
                xticklabels=["Predicted\nnormal", "Predicted\nanomaly"],
                yticklabels=["Actual\nnormal", "Actual\nattack"])
    ax.tick_params(labelsize=9)
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(outname + ".pdf")
    fig.savefig(outname + ".png", dpi=300)
    plt.close(fig)

draw(ae, T_ae, "Greens", "Fig2_AE_confusion")
draw(vae, T_vae, "Blues", "Fig7_VAE_confusion")
print("Saved Fig2_AE_confusion and Fig7_VAE_confusion (.pdf and .png)")