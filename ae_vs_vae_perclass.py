import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
from vae import Sampling, VAELossLayer

tf.keras.utils.set_random_seed(0)

data = joblib.load("models/processed_data.pkl")
X_test = np.asarray(data['X_test'])
y_test = np.asarray(data['y_test'])

ae = load_model("models/autoencoder.h5", compile=False)
vae = load_model("models/vae.keras",
                 custom_objects={'Sampling': Sampling, 'VAELossLayer': VAELossLayer})
T_ae = joblib.load("models/autoencoder_metadata.pkl")['threshold']
T_vae = joblib.load("models/vae_metadata.pkl")['threshold']

def flags(model, T):
    recon = model.predict(X_test, verbose=0)
    return np.mean(np.square(X_test - recon), axis=1) > T

f_ae = flags(ae, T_ae)
f_vae = flags(vae, T_vae)

names = ['Normal', 'DoS', 'Exploits', 'Fuzzers', 'Generic',
         'Reconnaissance', 'Shellcode', 'Worms', 'Backdoor', 'Analysis']
print(f"{'Class':<15}{'n':>7}{'AE flagged':>16}{'VAE flagged':>16}")
for c, name in enumerate(names):
    m = y_test == c
    print(f"{name:<15}{m.sum():>7}"
          f"{f_ae[m].sum():>8} ({f_ae[m].mean()*100:5.1f}%)"
          f"{f_vae[m].sum():>8} ({f_vae[m].mean()*100:5.1f}%)")