import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
def build_autoencoder(input_dim):

    model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(input_dim,)),

    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(4, activation="relu"),   # stronger bottleneck

    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(input_dim)
])

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    return model