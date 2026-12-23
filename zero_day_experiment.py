# ============================================================
# zero_day_experiment.py
# Tests whether the Autoencoder can catch an attack class
# it never saw labeled examples of (Backdoor), using
# reconstruction error alone — simulating a zero-day attack.
# ============================================================

import numpy as np
import joblib
from tensorflow.keras.models import load_model
from data_pipeline import load_data, clean_data, prepare_features

SAVE_DIR = "models/"
ZERO_DAY_CLASS_NAME = "Backdoor"  # from attack_map in data_pipeline.py
ZERO_DAY_LABEL = 8   # from attack_map in data_pipeline.py

def run_zero_day_experiment():
    print("=" * 50)
    print("ZERO-DAY EXPERIMENT STARTING")
    print("=" * 50)

    # Step 1: Load and clean data the same way data_pipeline.py does
    df = load_data()
    df = clean_data(df)
    X, y = prepare_features(df)

    # Step 2: Pull out only the Backdoor samples
    mask = (y == ZERO_DAY_LABEL)
    X_zero_day = X[mask]
    print(f"\nFound {X_zero_day.shape[0]} samples of class '{ZERO_DAY_CLASS_NAME}'")

    # Step 3: Load the EXISTING fitted scaler (do not refit)
    scaler = joblib.load(SAVE_DIR + "scaler.pkl")
    X_zero_day_scaled = scaler.transform(X_zero_day)

    # Step 4: Load the EXISTING trained autoencoder + threshold
    autoencoder = load_model(SAVE_DIR + "autoencoder.h5", compile=False)
    metadata = joblib.load(SAVE_DIR + "autoencoder_metadata.pkl")
    threshold = metadata["threshold"]
    print(f"Using existing threshold: {threshold:.6f}")

    # Step 5: Run reconstruction and compute error
    reconstructed = autoencoder.predict(X_zero_day_scaled, verbose=0)
    mse = np.mean(np.square(X_zero_day_scaled - reconstructed), axis=1)

    # Step 6: Compare against threshold
    flagged_as_anomaly = mse > threshold
    detection_rate = flagged_as_anomaly.mean() * 100
    miss_rate = 100 - detection_rate

    print("\n--- ZERO-DAY EXPERIMENT RESULTS ---")
    print(f"Held-out class:              {ZERO_DAY_CLASS_NAME}")
    print(f"Total samples tested:        {len(X_zero_day_scaled)}")
    print(f"Detected as anomalous:       {flagged_as_anomaly.sum()} ({detection_rate:.2f}%)")
    print(f"Missed (treated as normal):  {(~flagged_as_anomaly).sum()} ({miss_rate:.2f}%)")
    print(f"Mean reconstruction error:   {mse.mean():.6f}")
    print(f"Min / Max error:             {mse.min():.6f} / {mse.max():.6f}")

if __name__ == "__main__":
    run_zero_day_experiment()