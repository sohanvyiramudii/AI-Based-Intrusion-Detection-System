import numpy as np
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from tabnet_classifier import load_data, add_anomaly_feature

X_train, X_test, y_train, y_test, vae, threshold, metadata = load_data()
X_train_full = add_anomaly_feature(vae, X_train, metadata)
X_test_full = add_anomaly_feature(vae, X_test, metadata)
y_train_arr = np.asarray(y_train)
y_test_arr = np.asarray(y_test)

accs, f1s = [], []
for seed in [0, 1, 2]:
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, y_train_arr, test_size=0.1,
        random_state=seed, stratify=y_train_arr)
    model = TabNetClassifier(
        n_d=16, n_a=16, n_steps=4, gamma=1.5,
        n_independent=2, n_shared=2,
        seed=seed, verbose=0, device_name='cpu',
        optimizer_params=dict(lr=2e-2),
        scheduler_params={"step_size": 10, "gamma": 0.9},
        scheduler_fn=torch.optim.lr_scheduler.StepLR)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_name=['val'],
              eval_metric=['accuracy'], max_epochs=100, patience=15,
              batch_size=256, virtual_batch_size=128)
    pred = model.predict(X_test_full)
    accs.append(accuracy_score(y_test_arr, pred) * 100)
    f1s.append(f1_score(y_test_arr, pred, average='macro'))
    print(f"TabNet seed {seed}: acc {accs[-1]:.2f}  macro-F1 {f1s[-1]:.3f}", flush=True)

print(f">>> TabNet: acc {np.mean(accs):.2f} +/- {np.std(accs):.2f} | "
      f"macro-F1 {np.mean(f1s):.3f} +/- {np.std(f1s):.3f}")