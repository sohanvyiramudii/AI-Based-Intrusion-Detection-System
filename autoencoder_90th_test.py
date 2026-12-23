import numpy as np
import tensorflow as tf
import joblib
import os

SAVE_DIR = "models/"

def load_everything():
    print("Loading processed data...")
    data = joblib.load(os.path.join(SAVE_DIR, 'processed_data.pkl'))
    X_normal = data['X_normal']
    X_test   = data['X_test']
    y_test   = data['y_test']

    print("Loading trained autoencoder...")
    autoencoder = tf.keras.models.load_model(
        os.path.join(SAVE_DIR, 'autoencoder.h5'),
        compile=False
    )

    print(f"Normal samples: {X_normal.shape[0]}")
    print(f"Test samples:   {X_test.shape[0]}")
    return autoencoder, X_normal, X_test, y_test


def test_at_90th(autoencoder, X_normal, X_test, y_test):
    print("\nCalculating reconstruction error on normal traffic...")
    reconstructed_normal = autoencoder.predict(X_normal, verbose=0)
    mse_normal = np.mean(np.square(X_normal - reconstructed_normal), axis=1)

    threshold_90 = np.percentile(mse_normal, 90)
    print(f"New threshold (90th percentile): {threshold_90:.6f}")

    print("\nEvaluating on test data...")
    reconstructed_test = autoencoder.predict(X_test, verbose=0)
    mse_test = np.mean(np.square(X_test - reconstructed_test), axis=1)

    y_pred = (mse_test > threshold_90).astype(int)
    y_true = (y_test != 0).astype(int)

    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))

    print("\n" + "=" * 50)
    print("V1 AUTOENCODER @ 90th PERCENTILE RESULTS")
    print("=" * 50)
    print(f"  True Negative  (Normal correctly identified): {tn}")
    print(f"  False Positive (Normal flagged as attack):     {fp}")
    print(f"  False Negative (Attack missed entirely):       {fn}")
    print(f"  True Positive  (Attack correctly flagged):      {tp}")

    accuracy = (tn + tp) / (tn + fp + fn + tp)
    print(f"\nOverall binary accuracy: {accuracy*100:.2f}%")


if __name__ == "__main__":
    autoencoder, X_normal, X_test, y_test = load_everything()
    test_at_90th(autoencoder, X_normal, X_test, y_test)