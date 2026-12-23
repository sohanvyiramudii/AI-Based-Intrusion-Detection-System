import os
import time
import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
from pytorch_tabnet.tab_model import TabNetClassifier
from vae import Sampling, VAELossLayer

SAVE_DIR = "models/"

def vae_score(vae, rows, metadata):
    x = tf.constant(rows, dtype=tf.float32)
    recon = vae(x, training=False).numpy()
    mse = np.mean(np.square(rows - recon), axis=1)
    score = (mse - metadata['mse_min']) / (metadata['mse_max'] - metadata['mse_min'] + 1e-6)
    return np.clip(score, 0, 1)

def run_pipeline(vae, tabnet, metadata, rows):
    s = vae_score(vae, rows, metadata)
    return tabnet.predict_proba(np.column_stack([rows, s]))

def show(name, values):
    a = np.array(values)
    print(f"{name:<22} mean {a.mean():.2f} | median {np.median(a):.2f} | "
          f"p95 {np.percentile(a, 95):.2f} | min/max {a.min():.2f}/{a.max():.2f} ms")

def main(n_flows=500, n_warmup=20):
    print("Loading models...")
    vae = load_model(os.path.join(SAVE_DIR, 'vae.keras'),
                     custom_objects={'Sampling': Sampling, 'VAELossLayer': VAELossLayer})
    metadata = joblib.load(os.path.join(SAVE_DIR, 'vae_metadata.pkl'))
    tabnet = TabNetClassifier()
    tabnet.load_model(os.path.join(SAVE_DIR, 'tabnet_model.zip'))
    X_all = np.asarray(joblib.load(os.path.join(SAVE_DIR, 'processed_data.pkl'))['X_test'])
    X = X_all[:n_flows + n_warmup]

    for i in range(n_warmup):
        run_pipeline(vae, tabnet, metadata, X[i:i+1])

    vae_ms, tab_ms, total_ms = [], [], []
    for i in range(n_warmup, n_warmup + n_flows):
        row = X[i:i+1]
        t0 = time.perf_counter()
        s = vae_score(vae, row, metadata)
        t1 = time.perf_counter()
        tabnet.predict_proba(np.column_stack([row, s]))
        t2 = time.perf_counter()
        vae_ms.append((t1 - t0) * 1000)
        tab_ms.append((t2 - t1) * 1000)
        total_ms.append((t2 - t0) * 1000)

    print("\n--- SINGLE-FLOW LATENCY (inference only, CPU) ---")
    show("VAE scoring", vae_ms)
    show("TabNet", tab_ms)
    show("Total (VAE + TabNet)", total_ms)
    print(f"Single-flow throughput: {1000 / np.mean(total_ms):.1f} flows/sec")

    print("\n--- BATCH THROUGHPUT ---")
    for B in (100, 1000, 5000):
        batch = X_all[:B]
        run_pipeline(vae, tabnet, metadata, batch)
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            run_pipeline(vae, tabnet, metadata, batch)
            times.append(time.perf_counter() - t0)
        dt = np.mean(times)
        print(f"Batch {B}: {B / dt:.0f} flows/s ({dt / B * 1000:.3f} ms per flow)")

if __name__ == "__main__":
    main()