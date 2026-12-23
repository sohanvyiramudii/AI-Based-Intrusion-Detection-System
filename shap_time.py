import time, joblib, numpy as np, shap
from xgboost_classifier import load_data, add_anomaly_feature

X_train, X_test, y_train, y_test, ae, T, meta = load_data()
model = joblib.load("models/xgboost_model.pkl")
X = add_anomaly_feature(ae, X_test[:120], meta)

explainer = shap.TreeExplainer(model)

for i in range(20):                          # warm-up, not timed
    explainer.shap_values(X[i:i+1])

times = []
for i in range(20, 120):                     # 100 timed single-flow explanations
    t0 = time.perf_counter()
    explainer.shap_values(X[i:i+1])
    times.append((time.perf_counter() - t0) * 1000)

times = np.array(times)
print(f"SHAP TreeExplainer, 1 flow: mean {times.mean():.1f} ms | "
      f"median {np.median(times):.1f} | p95 {np.percentile(times, 95):.1f}")