from typing import Tuple

import numpy as np

from src.loss_functions import gradient, hessian, mse_loss, prepare_features
from src.metrics import TrainingHistory


def fit_newton(
    X: np.ndarray,
    y: np.ndarray,
    max_iter: int = 20,
    tol: float = 1e-10,
    damping: float = 1.0,
    add_bias: bool = True,
) -> Tuple[np.ndarray, TrainingHistory]:
    Xp = prepare_features(X, add_bias=add_bias)
    y = y.reshape(-1)
    theta = np.zeros(Xp.shape[1])

    losses = []
    weights = []

    H = hessian(Xp)
    reg = 1e-8 * np.eye(H.shape[0])

    for _ in range(max_iter):
        loss = mse_loss(Xp, y, theta)
        losses.append(loss)
        weights.append(theta.copy())

        grad = gradient(Xp, y, theta)
        step = np.linalg.solve(H + reg, grad)
        new_theta = theta - damping * step

        if np.linalg.norm(new_theta - theta) < tol:
            theta = new_theta
            break

        theta = new_theta

    return theta, TrainingHistory(losses=losses, weights=weights)
