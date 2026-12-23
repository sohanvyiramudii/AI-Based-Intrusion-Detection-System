# ============================================================
# autoencoder.py
# Member 2 — Deep Learning Engineer
# Job: Learn what NORMAL traffic looks like.
#      Anything it can't reconstruct properly = ATTACK
# ============================================================

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers
from tensorflow.keras.callbacks import EarlyStopping
import joblib
import os
import matplotlib.pyplot as plt

# ── Paths ─────────────────────────────────────────────────────
SAVE_DIR = "models/"
os.makedirs(SAVE_DIR, exist_ok=True)

# ── Step 1: Load processed data ───────────────────────────────
def load_data():
    """
    Loads the processed data saved by data_pipeline.py
    We only need X_normal — normal traffic samples
    Autoencoder trains ONLY on normal traffic
    """
    print("Loading processed data...")
    data = joblib.load(os.path.join(SAVE_DIR, 'processed_data.pkl'))
    X_normal = data['X_normal']
    X_train  = data['X_train']
    X_test   = data['X_test']
    print(f"Normal traffic samples: {X_normal.shape[0]}")
    print(f"Input features per sample: {X_normal.shape[1]}")
    return X_normal, X_train, X_test

# ── Step 2: Build Autoencoder ─────────────────────────────────
def build_autoencoder(input_dim):
    """
    Autoencoder = Encoder + Decoder

    ENCODER squeezes input down:
    45 features → 32 → 16 → 8 (bottleneck)

    DECODER expands back up:
    8 → 16 → 32 → 45 features

    Trained on normal traffic only.
    Normal traffic = low reconstruction error
    Attack traffic = high reconstruction error
    (because it never saw attacks during training)
    """
    print(f"\nBuilding Autoencoder with input dim: {input_dim}")

    # ── ENCODER ──────────────────────────────────────────
    input_layer = layers.Input(shape=(input_dim,))

    # Compress step by step
    x = layers.Dense(32, activation='relu')(input_layer)
    x = layers.Dropout(0.2)(x)  # randomly drop 20% to prevent overfitting

    x = layers.Dense(16, activation='relu')(x)
    x = layers.Dropout(0.2)(x)

    # Bottleneck — most compressed form
    bottleneck = layers.Dense(8, activation='relu', name='bottleneck')(x)

    # ── DECODER ──────────────────────────────────────────
    # Expand back step by step
    x = layers.Dense(16, activation='relu')(bottleneck)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.2)(x)

    # Output — same size as input (trying to reconstruct it)
    output_layer = layers.Dense(input_dim, activation='linear')(x)

    # ── BUILD MODEL ───────────────────────────────────────
    autoencoder = Model(input_layer, output_layer)
    autoencoder.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss='mse'  # mean squared error — how different is output from input
    )

    print(autoencoder.summary())
    return autoencoder

# ── Step 3: Train Autoencoder ─────────────────────────────────
def train_autoencoder(autoencoder, X_normal):
    """
    Trains autoencoder on normal traffic only.
    Input = Output (we want it to reconstruct itself)
    EarlyStopping stops training if no improvement after 10 epochs
    This prevents overfitting and saves time
    """
    print("\nTraining Autoencoder on normal traffic only...")
    print("This will take a few minutes...")

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,              # stop if no improvement for 10 epochs
        restore_best_weights=True # use best weights not last weights
    )

    history = autoencoder.fit(
        X_normal, X_normal,       # input = output (reconstruction)
        epochs=100,
        batch_size=32,
        validation_split=0.2,     # 20% of normal data for validation
        callbacks=[early_stop],
        verbose=1
    )

    print("\nTraining complete!")
    return history

# ── Step 4: Set Anomaly Threshold ─────────────────────────────
def set_threshold(autoencoder, X_normal):
    """
    After training, calculate reconstruction error on normal data.
    Set threshold = 95th percentile of those errors.

    Meaning: 95% of normal traffic will be BELOW this threshold
    Anything ABOVE threshold = flagged as anomaly/attack

    Why 95th percentile?
    Because some normal traffic is slightly unusual too.
    We don't want to flag everything as an attack!
    """
    print("\nCalculating anomaly threshold...")

    # Reconstruct normal traffic
    reconstructed = autoencoder.predict(X_normal, verbose=0)

    # Calculate error for each sample
    # MSE = mean of (original - reconstructed)^2
    mse = np.mean(np.square(X_normal - reconstructed), axis=1)

    # Threshold = 95th percentile
    threshold = np.percentile(mse, 95)

    print(f"Reconstruction error stats on normal traffic:")
    print(f"  Min:    {mse.min():.6f}")
    print(f"  Mean:   {mse.mean():.6f}")
    print(f"  Max:    {mse.max():.6f}")
    print(f"  Threshold (95th percentile): {threshold:.6f}")

    return threshold, mse

# ── Step 5: Plot Training History ─────────────────────────────
def plot_training(history):
    """
    Plots training loss vs validation loss over epochs.
    Both lines should go down and stay close together.
    If validation loss goes up = overfitting = bad
    This graph goes in your project report!
    """
    plt.figure(figsize=(10, 4))
    plt.plot(history.history['loss'],     label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Autoencoder Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'autoencoder_training.png'))
    print("Training graph saved to models/autoencoder_training.png")
    plt.show()

# ── Step 6: Test on full data ─────────────────────────────────
def evaluate(autoencoder, threshold, X_test):
    """
    Run autoencoder on test data.
    Count how many samples it flags as anomalies.
    This gives us an idea of detection rate.
    """
    print("\nEvaluating on test data...")
    reconstructed = autoencoder.predict(X_test, verbose=0)
    mse = np.mean(np.square(X_test - reconstructed), axis=1)
    anomalies = (mse > threshold).sum()
    print(f"Total test samples:   {len(X_test)}")
    print(f"Flagged as anomalies: {anomalies}")
    print(f"Anomaly rate:         {anomalies/len(X_test)*100:.2f}%")
    return mse

# ── Step 7: Save Model ────────────────────────────────────────
def save_model(autoencoder, threshold, mse_normal):
    """
    Saves trained autoencoder and threshold.
    xgboost_classifier.py and dashboard.py will load these.
    """
    print("\nSaving autoencoder...")

    # Save model
    autoencoder.save(os.path.join(SAVE_DIR, 'autoencoder.h5'))

    # Save threshold and normal MSE stats
    metadata = {
        'threshold':  threshold,
        'mse_min':    float(mse_normal.min()),
        'mse_mean':   float(mse_normal.mean()),
        'mse_max':    float(mse_normal.max()),
    }
    joblib.dump(metadata, os.path.join(SAVE_DIR, 'autoencoder_metadata.pkl'))

    print("Saved: models/autoencoder.h5")
    print("Saved: models/autoencoder_metadata.pkl")

# ── MAIN ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("AUTOENCODER TRAINING STARTING")
    print("=" * 50)

    X_normal, X_train, X_test = load_data()
    autoencoder                = build_autoencoder(X_normal.shape[1])
    history                    = train_autoencoder(autoencoder, X_normal)
    threshold, mse_normal      = set_threshold(autoencoder, X_normal)
    mse_test                   = evaluate(autoencoder, threshold, X_test)
    plot_training(history)
    save_model(autoencoder, threshold, mse_normal)

    print("\n" + "=" * 50)
    print("AUTOENCODER COMPLETE!")
    print("models/autoencoder.h5 is ready")
    print("=" * 50)