import joblib, numpy as np, tensorflow as tf
data = joblib.load("models/processed_data.pkl")
X = np.asarray(data['X_test']); y = np.asarray(data['y_test'])
ae = tf.keras.models.load_model("models/autoencoder.h5", compile=False)
mse = np.mean((X - ae.predict(X, batch_size=1024, verbose=0)) ** 2, axis=1)
print("median MSE, Normal :", np.median(mse[y == 0]))
print("median MSE, attacks:", np.median(mse[y != 0]))