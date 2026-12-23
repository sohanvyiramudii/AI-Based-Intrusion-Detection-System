import joblib
import xgboost as xgb
from sklearn.metrics import log_loss
from xgboost_classifier import load_data, add_anomaly_feature

X_train, X_test, y_train, y_test, ae, threshold, metadata = load_data()

# 1) Your saved AE + XGBoost model
model_full = joblib.load("models/xgboost_model.pkl")
X_test_full = add_anomaly_feature(ae, X_test, metadata)
print("AE + XGBoost TEST log-loss:",
      log_loss(y_test, model_full.predict_proba(X_test_full)))

# 2) Plain XGBoost, 42 features only
model_plain = xgb.XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    objective='multi:softprob', num_class=10, random_state=42
)
model_plain.fit(X_train, y_train)
print("XGBoost alone TEST log-loss:",
      log_loss(y_test, model_plain.predict_proba(X_test)))