import os, time, platform
import numpy as np
import joblib
import shap
from tensorflow.keras.models import load_model

M = "models"
ae = load_model(os.path.join(M, "autoencoder.h5"), compile=False)
meta = joblib.load(os.path.join(M, "autoencoder_metadata.pkl"))
clf = joblib.load(os.path.join(M, "xgboost_model.pkl"))
d = joblib.load(os.path.join(M, "processed_data.pkl"))
X = d["X_test"].astype(np.float32)   # (21548, 42), already scaled

MSE_MIN, MSE_MAX = meta["mse_min"], meta["mse_max"]

def ae_score(Xs):
    rec = ae.predict(Xs, verbose=0)
    mse = np.mean((Xs - rec) ** 2, axis=1)
    return (mse - MSE_MIN) / (MSE_MAX - MSE_MIN)

def build_input(Xs):
    return np.column_stack([Xs, ae_score(Xs)])   # 43 inputs

def pipeline(Xs):
    return clf.predict_proba(build_input(Xs))

def timeit(fn, n_runs, warmup=10):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return np.array(ts)

# 1) single flow
x1 = X[:1]
t1 = timeit(lambda: pipeline(x1), 300)
print(f"Single flow (AE + XGBoost): mean {t1.mean():.2f} ms | median {np.median(t1):.2f} ms | p95 {np.percentile(t1, 95):.2f} ms")

# 2) batch throughput
for B in (100, 1000, 5000):
    xb = X[:B]
    tb = timeit(lambda: pipeline(xb), 10, warmup=2)
    print(f"Batch {B}: {tb.mean():.1f} ms per batch | {B / (tb.mean() / 1000):.0f} flows/s | {tb.mean() / B:.3f} ms per flow")

# 3) component breakdown (single flow)
ta = timeit(lambda: ae_score(x1), 300)
xin = build_input(x1)
tx = timeit(lambda: clf.predict_proba(xin), 300)
print(f"AE only: {ta.mean():.2f} ms | XGBoost only: {tx.mean():.2f} ms")

# 4) SHAP, timed separately
expl = shap.TreeExplainer(clf)
ts_ = timeit(lambda: expl.shap_values(xin), 20, warmup=2)
print(f"SHAP (1 flow): mean {ts_.mean():.1f} ms")

print("CPU:", platform.processor(), "| OS:", platform.platform(), "| GPU used: no | logical cores:", os.cpu_count())