import numpy as np


def prepare_features(X: np.ndarray, add_bias: bool = True) -> np.ndarray:
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if add_bias:
        ones = np.ones((X.shape[0], 1))
        X = np.hstack([ones, X])
    return X


def mse_loss(X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    preds = X @ theta
    error = preds - y
    return float(np.mean(error**2))


def gradient(X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    preds = X @ theta
    error = preds - y
    return (2 / n) * (X.T @ error)


def hessian(X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    return (2 / n) * (X.T @ X)


def predict_linear(X: np.ndarray, theta: np.ndarray, add_bias: bool = True) -> np.ndarray:
    Xp = prepare_features(X, add_bias=add_bias)
    return Xp @ theta
