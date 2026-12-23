import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from vae import Sampling, VAELossLayer

tf.keras.utils.set_random_seed(0)

data = joblib.load("models/processed_data.pkl")
X_test = np.asarray(data['X_test'])
y_attack = (np.asarray(data['y_test']) != 0).astype(int)

ae = load_model("models/autoencoder.h5", compile=False)
vae = load_model("models/vae.keras",
                 custom_objects={'Sampling': Sampling, 'VAELossLayer': VAELossLayer})
T_ae = joblib.load("models/autoencoder_metadata.pkl")['threshold']
T_vae = joblib.load("models/vae_metadata.pkl")['threshold']

def mse_scores(model):
    recon = model.predict(X_test, verbose=0)
    return np.mean(np.square(X_test - recon), axis=1)

def report(name, scores, T):
    pred = scores > T
    tpr = pred[y_attack == 1].mean() * 100
    fpr = pred[y_attack == 0].mean() * 100
    fpr_curve, tpr_curve, _ = roc_curve(y_attack, scores)
    tpr_at_5 = np.interp(0.05, fpr_curve, tpr_curve) * 100
    print(f"{name}: AUC {roc_auc_score(y_attack, scores):.3f} | "
          f"PR-AUC {average_precision_score(y_attack, scores):.3f} | "
          f"own threshold {T:.4f}: TPR {tpr:.1f}%, FPR {fpr:.1f}% | "
          f"TPR at 5% FPR {tpr_at_5:.1f}%")

report("Autoencoder", mse_scores(ae), T_ae)
report("VAE", mse_scores(vae), T_vae)