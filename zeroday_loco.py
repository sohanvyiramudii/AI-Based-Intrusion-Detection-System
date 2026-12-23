import joblib, numpy as np, tensorflow as tf, xgboost as xgb

HELD = [7, 8]   # 7 = Worms, 8 = Backdoor. Add 6 (Shellcode), 9 (Analysis) if time allows.
NAMES = ['Normal','DoS','Exploits','Fuzzers','Generic','Reconnaissance',
         'Shellcode','Worms','Backdoor','Analysis']

data = joblib.load("models/processed_data.pkl")
X_train, X_test = np.asarray(data['X_train']), np.asarray(data['X_test'])
y_train, y_test = np.asarray(data['y_train']), np.asarray(data['y_test'])
meta = joblib.load("models/autoencoder_metadata.pkl")
T = meta['threshold']
ae = tf.keras.models.load_model("models/autoencoder.h5", compile=False)

def ae_scores(X):
    rec = ae.predict(X, batch_size=1024, verbose=0)
    mse = np.mean((X - rec) ** 2, axis=1)
    score = (mse - meta['mse_min']) / (meta['mse_max'] - meta['mse_min'] + 1e-6)
    return mse, np.clip(score, 0, 1)

_, s_tr = ae_scores(X_train)
mse_te, s_te = ae_scores(X_test)
Xtr = np.column_stack([X_train, s_tr])
Xte = np.column_stack([X_test, s_te])
ae_flag = mse_te > T
normal = (y_test == 0)

for c in HELD:
    print(f"\n===== Held-out class: {NAMES[c]} =====")
    keep = y_train != c
    classes = np.unique(y_train[keep])
    remap = {old: i for i, old in enumerate(classes)}
    ytr = np.array([remap[v] for v in y_train[keep]])

    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        objective='multi:softmax', random_state=42, eval_metric='mlogloss')
    model.fit(Xtr[keep], ytr, verbose=False)

    pred = classes[model.predict(Xte)]
    held = (y_test == c)
    xgb_att = pred != 0
    pipeline = ae_flag | xgb_att

    print(f"Held-out test samples: {held.sum()}")
    print(f"{'':28s}{'detected on held-out':>22s}{'false alarm on Normal':>24s}")
    for name, flag in [("AE only", ae_flag), ("XGBoost only (non-Normal)", xgb_att),
                       ("AE OR XGBoost (pipeline)", pipeline)]:
        print(f"{name:28s}{flag[held].sum():>6d}/{held.sum()} ({flag[held].mean()*100:5.1f}%){flag[normal].mean()*100:>18.1f}%")

    print("XGBoost labels given to the unseen class:")
    for k in np.unique(pred[held]):
        print(f"   {NAMES[k]:15s} {(pred[held] == k).sum()}")