# fix.py — run this once to convert old format to new format
import tensorflow as tf

print("Loading old model...")
model = tf.keras.models.load_model(
    'models/autoencoder.h5',
    compile=False
)

model.compile(optimizer='adam', loss='mse')

print("Saving in new format...")
model.save('models/autoencoder.keras')

print("DONE! autoencoder.keras saved!")