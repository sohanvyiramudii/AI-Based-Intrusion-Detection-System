import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers
from tensorflow.keras.callbacks import EarlyStopping
import joblib
import os
import matplotlib.pyplot as plt

SAVE_DIR = "models/"
os.makedirs(SAVE_DIR, exist_ok=True)


class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


class VAELossLayer(layers.Layer):
    def call(self, inputs):
        original, reconstruction, z_mean, z_log_var = inputs

        reconstruction_loss = tf.reduce_mean(
            tf.reduce_sum(tf.square(original - reconstruction), axis=1)
        )

        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
        )

        kl_weight = 0.001
        total_loss = reconstruction_loss + kl_weight * kl_loss

        self.add_loss(total_loss)

        return reconstruction


def load_data():
    print("Loading processed data...")
    data = joblib.load(os.path.join(SAVE_DIR, 'processed_data.pkl'))
    X_normal = data['X_normal']
    X_train  = data['X_train']
    X_test   = data['X_test']
    print(f"Normal traffic samples: {X_normal.shape[0]}")
    print(f"Input features per sample: {X_normal.shape[1]}")
    return X_normal, X_train, X_test


def build_vae(input_dim, latent_dim=16):
    encoder_inputs = layers.Input(shape=(input_dim,))

    x = layers.Dense(32, activation='relu')(encoder_inputs)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(16, activation='relu')(x)
    x = layers.Dropout(0.2)(x)

    z_mean = layers.Dense(latent_dim, name='z_mean')(x)
    z_log_var = layers.Dense(latent_dim, name='z_log_var')(x)

    z = Sampling()([z_mean, z_log_var])

    encoder = Model(encoder_inputs, [z_mean, z_log_var, z], name='encoder')

    latent_inputs = layers.Input(shape=(latent_dim,))

    x = layers.Dense(16, activation='relu')(latent_inputs)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.2)(x)

    decoder_outputs = layers.Dense(input_dim, activation='linear')(x)

    decoder = Model(latent_inputs, decoder_outputs, name='decoder')

    z_mean, z_log_var, z = encoder(encoder_inputs)
    reconstruction = decoder(z)

    outputs = VAELossLayer()([encoder_inputs, reconstruction, z_mean, z_log_var])

    vae = Model(encoder_inputs, outputs, name='vae')
    vae.compile(optimizer=optimizers.Adam(learning_rate=0.001))

    print(vae.summary())
    return vae, encoder, decoder


def train_vae(vae, X_normal):
    print("\nTraining VAE on normal traffic only...")
    print("This will take a few minutes...")

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )

    history = vae.fit(
        X_normal, X_normal,
        epochs=100,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1
    )

    print("\nTraining complete!")
    return history


def set_threshold(vae, X_normal, percentile=90):
    print("\nCalculating anomaly threshold...")

    reconstructed = vae.predict(X_normal, verbose=0)
    mse = np.mean(np.square(X_normal - reconstructed), axis=1)
    threshold = np.percentile(mse, percentile)

    print(f"Reconstruction error stats on normal traffic:")
    print(f"  Min:    {mse.min():.6f}")
    print(f"  Mean:   {mse.mean():.6f}")
    print(f"  Max:    {mse.max():.6f}")
    print(f"  Threshold ({percentile}th percentile): {threshold:.6f}")

    return threshold, mse


def plot_training(history):
    plt.figure(figsize=(10, 4))
    plt.plot(history.history['loss'],     label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('VAE Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Reconstruction + KL)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'vae_training.png'))
    print("Training graph saved to models/vae_training.png")
    plt.show()


def evaluate(vae, threshold, X_test):
    print("\nEvaluating on test data...")
    reconstructed = vae.predict(X_test, verbose=0)
    mse = np.mean(np.square(X_test - reconstructed), axis=1)
    anomalies = (mse > threshold).sum()
    print(f"Total test samples:   {len(X_test)}")
    print(f"Flagged as anomalies: {anomalies}")
    print(f"Anomaly rate:         {anomalies/len(X_test)*100:.2f}%")
    return mse


def save_model(vae, threshold, mse_normal):
    print("\nSaving VAE...")

    vae.save(os.path.join(SAVE_DIR, 'vae.keras'))

    metadata = {
        'threshold':  threshold,
        'mse_min':    float(mse_normal.min()),
        'mse_mean':   float(mse_normal.mean()),
        'mse_max':    float(mse_normal.max()),
    }
    joblib.dump(metadata, os.path.join(SAVE_DIR, 'vae_metadata.pkl'))

    print("Saved: models/vae.keras")
    print("Saved: models/vae_metadata.pkl")


if __name__ == "__main__":
    print("=" * 50)
    print("VAE TRAINING STARTING")
    print("=" * 50)

    X_normal, X_train, X_test = load_data()
    vae, encoder, decoder = build_vae(X_normal.shape[1], latent_dim=8)
    history = train_vae(vae, X_normal)
    threshold, mse_normal = set_threshold(vae, X_normal, percentile=95)
    mse_test = evaluate(vae, threshold, X_test)
    plot_training(history)
    save_model(vae, threshold, mse_normal)

    print("\n" + "=" * 50)
    print("VAE COMPLETE!")
    print("models/vae.keras is ready")
    print("=" * 50)
    