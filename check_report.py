import joblib
from sklearn.metrics import classification_report, accuracy_score
from xgboost_classifier import load_data, add_anomaly_feature, ATTACK_NAMES

X_train, X_test, y_train, y_test, ae, threshold, metadata = load_data()
model = joblib.load("models/xgboost_model.pkl")
X_test_full = add_anomaly_feature(ae, X_test, metadata)
pred = model.predict(X_test_full)

print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred,
      target_names=list(ATTACK_NAMES.values()), digits=2))