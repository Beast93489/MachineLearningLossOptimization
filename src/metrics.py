from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class TrainingHistory:
    losses: List[float]
    weights: List[np.ndarray]


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot)


def summarize_results(
    name: str,
    history: TrainingHistory,
    y_true: np.ndarray,
    y_pred: np.ndarray,
):
    print(f"\n=== {name} ===")
    print(f"Iterations: {len(history.losses)}")
    print(f"Initial loss: {history.losses[0]:.6f}")
    print(f"Final loss: {history.losses[-1]:.6f}")
    print(f"R^2 score: {r2_score(y_true, y_pred):.6f}")
