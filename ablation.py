import joblib
import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score, f1_score

data = joblib.load("models/processed_data.pkl")
X_train, X_test = data['X_train'], data['X_test']
y_train, y_test = data['y_train'], data['y_test']

model = xgb.XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    objective='multi:softmax', num_class=10,
    random_state=42, eval_metric='mlogloss'
)
model.fit(X_train, y_train,
          eval_set=[(X_test, y_test)],
          verbose=50)
y_pred = model.predict(X_test)

names = ['Normal', 'DoS', 'Exploits', 'Fuzzers', 'Generic',
         'Reconnaissance', 'Shellcode', 'Worms', 'Backdoor', 'Analysis']
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Macro-F1:", f1_score(y_test, y_pred, average='macro'))
print(classification_report(y_test, y_pred, target_names=names))