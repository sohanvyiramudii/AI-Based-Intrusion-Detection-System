import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
from xgboost_classifier import load_data, add_anomaly_feature

X_train, X_test, y_train, y_test, ae, threshold, metadata = load_data()
X_train_ae = add_anomaly_feature(ae, X_train, metadata)
X_test_ae = add_anomaly_feature(ae, X_test, metadata)

def make_xgb(seed):
    return xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        objective='multi:softmax', num_class=10, random_state=seed)

def make_rf(seed):
    return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)

def make_mlp(seed):
    return MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True,
                         max_iter=60, random_state=seed)

experiments = [
    ("XGBoost (42 features)", make_xgb, X_train, X_test),
    ("AE + XGBoost (43 inputs)", make_xgb, X_train_ae, X_test_ae),
    ("Random Forest (42 features)", make_rf, X_train, X_test),
    ("MLP (42 features)", make_mlp, X_train, X_test),
]

for name, maker, Xtr, Xte in experiments:
    accs, f1s = [], []
    for seed in [0, 1, 2]:
        model = maker(seed)
        model.fit(Xtr, y_train)
        pred = model.predict(Xte)
        accs.append(accuracy_score(y_test, pred) * 100)
        f1s.append(f1_score(y_test, pred, average='macro'))
        print(f"{name} seed {seed}: acc {accs[-1]:.2f}  macro-F1 {f1s[-1]:.3f}", flush=True)
    print(f">>> {name}: acc {np.mean(accs):.2f} +/- {np.std(accs):.2f} | "
          f"macro-F1 {np.mean(f1s):.3f} +/- {np.std(f1s):.3f}\n", flush=True)