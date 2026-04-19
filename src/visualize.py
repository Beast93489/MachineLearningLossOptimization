from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.metrics import TrainingHistory


def plot_loss_curves(
    gd_history: TrainingHistory,
    newton_history: TrainingHistory,
    output_dir: str = "outputs",
    show_plot: bool = True,
):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(gd_history.losses, label="Gradient Descent")
    plt.plot(newton_history.losses, label="Newton's Method")
    plt.xlabel("Iteration")
    plt.ylabel("MSE Loss")
    plt.title("Loss Convergence Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "loss_convergence_comparison.png", dpi=200)
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_predictions(
    X: np.ndarray,
    y: np.ndarray,
    gd_preds: np.ndarray,
    newton_preds: np.ndarray,
    output_dir: str = "outputs",
    show_plot: bool = True,
):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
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
    plt.savefig(Path(output_dir) / "regression_fit_comparison.png", dpi=200)
    if show_plot:
        plt.show()
    else:
        plt.close()
