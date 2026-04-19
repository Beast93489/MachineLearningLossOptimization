import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class TrainingHistory:
    losses: List[float]
    weights: List[np.ndarray]


class LinearRegressionLossOptimizer:
    def __init__(self, add_bias: bool = True):
        self.add_bias = add_bias
        self.theta = None

    def _prepare_features(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.add_bias:
            ones = np.ones((X.shape[0], 1))
            X = np.hstack([ones, X])
        return X

    def mse_loss(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
        preds = X @ theta
        error = preds - y
        return float(np.mean(error ** 2))

    def gradient(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        preds = X @ theta
        error = preds - y
        return (2 / n) * (X.T @ error)

    def hessian(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        return (2 / n) * (X.T @ X)

    def fit_gradient_descent(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = 0.1,
        max_iter: int = 200,
        tol: float = 1e-8,
    ) -> TrainingHistory:
        Xp = self._prepare_features(X)
        y = y.reshape(-1)
        theta = np.zeros(Xp.shape[1])

        losses = []
        weights = []

        for _ in range(max_iter):
            loss = self.mse_loss(Xp, y, theta)
            losses.append(loss)
            weights.append(theta.copy())

            grad = self.gradient(Xp, y, theta)
            new_theta = theta - learning_rate * grad

            if np.linalg.norm(new_theta - theta) < tol:
                theta = new_theta
                break

            theta = new_theta

        self.theta = theta
        return TrainingHistory(losses=losses, weights=weights)

    def fit_newton(
        self,
        X: np.ndarray,
        y: np.ndarray,
        max_iter: int = 20,
        tol: float = 1e-10,
        damping: float = 1.0,
    ) -> TrainingHistory:
        Xp = self._prepare_features(X)
        y = y.reshape(-1)
        theta = np.zeros(Xp.shape[1])

        losses = []
        weights = []

        H = self.hessian(Xp)
        reg = 1e-8 * np.eye(H.shape[0])

        for _ in range(max_iter):
            loss = self.mse_loss(Xp, y, theta)
            losses.append(loss)
            weights.append(theta.copy())

            grad = self.gradient(Xp, y, theta)
            step = np.linalg.solve(H + reg, grad)
            new_theta = theta - damping * step

            if np.linalg.norm(new_theta - theta) < tol:
                theta = new_theta
                break

            theta = new_theta

        self.theta = theta
        return TrainingHistory(losses=losses, weights=weights)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.theta is None:
            raise ValueError("Model is not trained yet.")
        Xp = self._prepare_features(X)
        return Xp @ self.theta



def generate_synthetic_data(n_samples: int = 120, noise_std: float = 2.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 10, size=(n_samples, 1))
    true_slope = 3.5
    true_intercept = 5.0
    noise = rng.normal(0, noise_std, size=n_samples)
    y = true_intercept + true_slope * X[:, 0] + noise
    return X, y



def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot)



def summarize_results(name: str, history: TrainingHistory, y_true: np.ndarray, y_pred: np.ndarray):
    print(f"\n=== {name} ===")
    print(f"Iterations: {len(history.losses)}")
    print(f"Initial loss: {history.losses[0]:.6f}")
    print(f"Final loss: {history.losses[-1]:.6f}")
    print(f"R^2 score: {r2_score(y_true, y_pred):.6f}")



def plot_loss_curves(gd_history: TrainingHistory, newton_history: TrainingHistory):
    plt.figure(figsize=(8, 5))
    plt.plot(gd_history.losses, label="Gradient Descent")
    plt.plot(newton_history.losses, label="Newton's Method")
    plt.xlabel("Iteration")
    plt.ylabel("MSE Loss")
    plt.title("Loss Convergence Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("loss_convergence_comparison.png", dpi=200)
    plt.show()



def plot_predictions(X: np.ndarray, y: np.ndarray, gd_preds: np.ndarray, newton_preds: np.ndarray):
    order = np.argsort(X[:, 0])
    x_sorted = X[order, 0]

    plt.figure(figsize=(8, 5))
    plt.scatter(X[:, 0], y, alpha=0.7, label="Actual Data")
    plt.plot(x_sorted, gd_preds[order], label="Gradient Descent Fit")
    plt.plot(x_sorted, newton_preds[order], label="Newton Fit")
    plt.xlabel("X")
    plt.ylabel("y")
    plt.title("Regression Fit Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("regression_fit_comparison.png", dpi=200)
    plt.show()



def main():
    X, y = generate_synthetic_data()

    gd_model = LinearRegressionLossOptimizer()
    gd_history = gd_model.fit_gradient_descent(X, y, learning_rate=0.01, max_iter=300)
    gd_preds = gd_model.predict(X)

    newton_model = LinearRegressionLossOptimizer()
    newton_history = newton_model.fit_newton(X, y, max_iter=10, damping=1.0)
    newton_preds = newton_model.predict(X)

    summarize_results("Gradient Descent", gd_history, y, gd_preds)
    summarize_results("Newton's Method", newton_history, y, newton_preds)

    print("\nLearned parameters:")
    print(f"Gradient Descent theta: {gd_model.theta}")
    print(f"Newton theta: {newton_model.theta}")

    plot_loss_curves(gd_history, newton_history)
    plot_predictions(X, y, gd_preds, newton_preds)


if __name__ == "__main__":
    main()
