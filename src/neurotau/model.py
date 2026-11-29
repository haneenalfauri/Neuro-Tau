"""Multi-output MLP regressors.

Every model follows the same small interface so the cross-validation code
does not depend on the framework:

    model = factory(params, input_dim, output_dim)
    model.fit(X, y, sample_weight=w)
    y_hat = model.predict(X)

``keras_mlp`` is the model used in the study. ``sklearn_mlp`` is a
lightweight stand-in for quick checks and unit tests on machines without
TensorFlow.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class Regressor(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None): ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...


class KerasMLP:
    """Fully connected network with one linear output per brain region."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_layers: int = 3,
        units: int = 64,
        activation: str = "elu",
        learning_rate: float = 1e-3,
        epochs: int = 400,
        batch_size: int = 32,
        l2: float = 0.0,
        dropout: float = 0.0,
        patience: int | None = 50,
        seed: int = 0,
    ):
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        reg = tf.keras.regularizers.l2(l2) if l2 else None

        layers = [tf.keras.Input(shape=(input_dim,))]
        for _ in range(hidden_layers):
            layers.append(tf.keras.layers.Dense(units, activation=activation, kernel_regularizer=reg))
            if dropout:
                layers.append(tf.keras.layers.Dropout(dropout))
        layers.append(tf.keras.layers.Dense(output_dim))

        self.model = tf.keras.Sequential(layers)
        self.model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate), loss="mae")
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience

    def fit(self, X, y, sample_weight=None):
        import tensorflow as tf

        callbacks = []
        validation_split = 0.0
        if self.patience:
            # Early stopping on a slice of the *training* data only; the
            # held-out fold is never seen during fitting.
            validation_split = 0.15
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    patience=self.patience, restore_best_weights=True
                )
            )
        self.model.fit(
            X,
            y,
            sample_weight=sample_weight,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=0,
        )
        return self

    def predict(self, X):
        return self.model.predict(X, verbose=0)


def keras_mlp(params: dict[str, Any], input_dim: int, output_dim: int) -> KerasMLP:
    return KerasMLP(input_dim, output_dim, **params)


class SklearnMLP:
    """scikit-learn MLP with the same interface (no sample-weight support)."""

    def __init__(self, input_dim, output_dim, hidden_layers=2, units=32,
                 activation="relu", learning_rate=1e-3, epochs=300, l2=1e-4, seed=0, **_):
        from sklearn.neural_network import MLPRegressor

        act = {"elu": "relu", "leaky_relu": "relu", "swish": "relu"}.get(activation, activation)
        self.model = MLPRegressor(
            hidden_layer_sizes=(units,) * hidden_layers,
            activation=act,
            learning_rate_init=learning_rate,
            max_iter=epochs,
            alpha=l2,
            early_stopping=True,
            random_state=seed,
        )

    def fit(self, X, y, sample_weight=None):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X).reshape(len(X), -1)


def sklearn_mlp(params: dict[str, Any], input_dim: int, output_dim: int) -> SklearnMLP:
    return SklearnMLP(input_dim, output_dim, **params)


class MeanChange:
    """Predicts zero in standardised target space.

    Used through ``cv.fit_predict`` this returns the average regional change
    seen in the training data, a slightly stronger baseline than assuming
    no change at all.
    """

    def __init__(self, input_dim=None, output_dim=None, **_):
        self.output_dim = output_dim

    def fit(self, X, y, sample_weight=None):
        self.output_dim = y.shape[1]
        return self

    def predict(self, X):
        return np.zeros((len(X), self.output_dim), dtype=np.float32)


FACTORIES = {"keras": keras_mlp, "sklearn": sklearn_mlp}
