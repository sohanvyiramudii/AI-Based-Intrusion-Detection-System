import joblib, numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

data = joblib.load("models/processed_data.pkl")
X_normal = np.asarray(data['X_normal'])
X_test = np.asarray(data['X_test'])
y_attack = (np.asarray(data['y_test']) != 0).astype(int)

def report(name, model):
    s_ref = -model.decision_function(X_normal)   # higher = more anomalous
    s_test = -model.decision_function(X_test)
    T = np.percentile(s_ref, 95)                 # same 95th-percentile rule as the AE
    flag = s_test > T
    tpr = flag[y_attack == 1].mean() * 100
    fpr = flag[y_attack == 0].mean() * 100
    f, t, _ = roc_curve(y_attack, s_test)
    tpr5 = np.interp(0.05, f, t) * 100
    print(f"{name}: AUC {roc_auc_score(y_attack, s_test):.3f} | "
          f"PR-AUC {average_precision_score(y_attack, s_test):.3f} | "
          f"own threshold: TPR {tpr:.1f}%, FPR {fpr:.1f}% | TPR at 5% FPR {tpr5:.1f}%",
          flush=True)
    return s_test

iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1).fit(X_normal)
s_iso = report("Isolation Forest", iso)

rng = np.random.RandomState(42)
sub = X_normal[rng.choice(len(X_normal), 10000, replace=False)]
ocsvm = OneClassSVM(kernel='rbf', gamma='scale', nu=0.05).fit(sub)
s_svm = report("One-Class SVM (10,000 benign flows, untuned)", ocsvm)

np.savez("models/scores_if_svm.npz", y_attack=y_attack, iso=s_iso, svm=s_svm)
print("Saved models/scores_if_svm.npz")