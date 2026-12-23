import time
import numpy as np
import joblib
import tensorflow as tf
import os

SAVE_DIR = "models/"

def ae_score(autoencoder, rows, metadata):
    """Direct call (no predict() overhead). Returns normalized AE score."""
    x = tf.constant(rows, dtype=tf.float32)
    recon = autoencoder(x, training=False).numpy()
    mse = np.mean(np.square(rows - recon), axis=1)
    score = (mse - metadata['mse_min']) / (metadata['mse_max'] - metadata['mse_min'] + 1e-6)
    return np.clip(score, 0, 1)

def run_pipeline(autoencoder, xgb_model, metadata, rows):
    s = ae_score(autoencoder, rows, metadata)
    return xgb_model.predict_proba(np.column_stack([rows, s]))

def show(name, values):
    a = np.array(values)
    print(f"{name:<22} mean {a.mean():.2f} | median {np.median(a):.2f} | "
          f"p95 {np.percentile(a, 95):.2f} | min/max {a.min():.2f}/{a.max():.2f} ms")

def main(n_flows=500, n_warmup=20):
    print("Loading models...")
    xgb_model = joblib.load(os.path.join(SAVE_DIR, 'xgboost_model.pkl'))
    autoencoder = tf.keras.models.load_model(
        os.path.join(SAVE_DIR, 'autoencoder.h5'), compile=False)
    metadata = joblib.load(os.path.join(SAVE_DIR, 'autoencoder_metadata.pkl'))
    data = joblib.load(os.path.join(SAVE_DIR, 'processed_data.pkl'))
    X_all = data['X_test']
    X = X_all[:n_flows + n_warmup]

    # Warm-up (not timed)
    for i in range(n_warmup):
        run_pipeline(autoencoder, xgb_model, metadata, X[i:i+1])

    ae_ms, xgb_ms, total_ms = [], [], []
    for i in range(n_warmup, n_warmup + n_flows):
        row = X[i:i+1]
        t0 = time.perf_counter()
        s = ae_score(autoencoder, row, metadata)
        t1 = time.perf_counter()
        xgb_model.predict_proba(np.column_stack([row, s]))
        t2 = time.perf_counter()
        ae_ms.append((t1 - t0) * 1000)
        xgb_ms.append((t2 - t1) * 1000)
        total_ms.append((t2 - t0) * 1000)

    print("\n--- SINGLE-FLOW LATENCY (inference only, CPU) ---")
    show("AE scoring", ae_ms)
    show("XGBoost", xgb_ms)
    show("Total (AE + XGBoost)", total_ms)
    print(f"Single-flow throughput: {1000 / np.mean(total_ms):.1f} flows/sec")

    print("\n--- BATCH THROUGHPUT ---")
    for B in (100, 1000, 5000):
        batch = X_all[:B]
        run_pipeline(autoencoder, xgb_model, metadata, batch)  # warm-up
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            run_pipeline(autoencoder, xgb_model, metadata, batch)
            times.append(time.perf_counter() - t0)
        dt = np.mean(times)
        print(f"Batch {B}: {B / dt:.0f} flows/s ({dt / B * 1000:.3f} ms per flow)")

if __name__ == "__main__":
    main()