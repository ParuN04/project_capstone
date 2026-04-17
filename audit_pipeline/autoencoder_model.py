try:
    import tensorflow as tf
except ImportError:
    tf = None

from sklearn.neural_network import MLPRegressor


class SklearnAutoencoder:
    def __init__(self, input_dim: int):
        self.input_dim = input_dim
        self.model = MLPRegressor(
            hidden_layer_sizes=(32, 16, 4, 16, 32),
            activation="relu",
            solver="adam",
            random_state=42,
            max_iter=200,
        )

    def fit(self, X, y, epochs=25, batch_size=64, validation_split=0.2):
        # Keep signature compatible with tf.keras model.fit used elsewhere.
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)


def build_autoencoder(input_dim):
    if tf is None:
        return SklearnAutoencoder(input_dim)

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(4, activation="relu"),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(input_dim),
        ]
    )

    model.compile(optimizer="adam", loss="mse")
    return model