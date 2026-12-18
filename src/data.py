"""Shared data loading & preprocessing for all experiments."""
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.datasets import fashion_mnist

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
SEED = 42


def load_data(val_size=10000, flatten=False):
    """
    Returns (X_train, y_train), (X_val, y_val), (X_test, y_test)

    - Splits the original 60k training set into train / validation
      (stratified, fixed seed). The official 10k test set is untouched.
    - Scales pixels from [0, 255] to [0, 1]. This uses a fixed constant
      (255), not statistics from the data, so there is no data leakage.
    - flatten=True  -> shape (n, 784)      for sklearn models
      flatten=False -> shape (n, 28, 28, 1) for CNNs
    """
    (X_full, y_full), (X_test, y_test) = fashion_mnist.load_data()

    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=val_size,
        stratify=y_full, random_state=SEED)

    def prep(X):
        X = X.astype("float32") / 255.0
        return X.reshape(len(X), -1) if flatten else X[..., np.newaxis]

    return ((prep(X_train), y_train),
            (prep(X_val), y_val),
            (prep(X_test), y_test))