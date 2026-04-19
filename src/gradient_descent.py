from typing import Tuple

import numpy as np

from src.loss_functions import gradient, mse_loss, prepare_features
from src.metrics import TrainingHistory


def fit_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.1,
    max_iter: int = 200,
    tol: float = 1e-8,
    add_bias: bool = True,
) -> Tuple[np.ndarray, TrainingHistory]:
    Xp = prepare_features(X, add_bias=add_bias)
    y = y.reshape(-1)
    theta = np.zeros(Xp.shape[1])

    losses = []
    weights = []

    for _ in range(max_iter):
        loss = mse_loss(Xp, y, theta)
        losses.append(loss)
        weights.append(theta.copy())

        grad = gradient(Xp, y, theta)
        new_theta = theta - learning_rate * grad

        if np.linalg.norm(new_theta - theta) < tol:
            theta = new_theta
            break

        theta = new_theta

    return theta, TrainingHistory(losses=losses, weights=weights)
