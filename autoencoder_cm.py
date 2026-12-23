# autoencoder_cm.py — run once
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

SAVE_DIR = "models/"

data        = joblib.load(f'{SAVE_DIR}processed_data.pkl')
metadata    = joblib.load(f'{SAVE_DIR}autoencoder_metadata.pkl')
autoencoder = tf.keras.models.load_model(f'{SAVE_DIR}autoencoder.keras')

X_test    = data['X_test']
y_test    = data['y_test'].values
threshold = metadata['threshold']

# Get reconstruction error
reconstructed = autoencoder.predict(X_test, verbose=0)
mse           = np.mean(np.square(X_test - reconstructed), axis=1)

# Binary predictions
ae_pred  = (mse > threshold).astype(int)  # 1 = anomaly
y_binary = (y_test != 0).astype(int)      # 1 = attack

from sklearn.metrics import confusion_matrix, classification_report
cm = confusion_matrix(y_binary, ae_pred)

print(classification_report(
    y_binary, ae_pred,
    target_names=['Normal', 'Attack']
))

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=['Predicted Normal', 'Predicted Anomaly'],
    yticklabels=['Actual Normal', 'Actual Attack']
)
plt.title('Autoencoder — Binary Confusion Matrix\n(Normal vs Anomaly Detection)')
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}autoencoder_confusion_matrix.png', dpi=150)
print("Saved: models/autoencoder_confusion_matrix.png")