import numpy as np
import pandas as pd


def load_csv_data(file_path: str, feature_cols, target_col: str):
    df = pd.read_csv(file_path)

    if isinstance(feature_cols, str):
        feature_cols = [feature_cols]

    required_cols = feature_cols + [target_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns in '{file_path}': {missing_cols}"
        )

    # Keep features 2D even when there is only one feature column.
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target_col].to_numpy(dtype=float)
    return X, y


def generate_synthetic_data(
    n_samples: int = 120,
    noise_std: float = 2.0,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 10, size=(n_samples, 1))
    true_slope = 3.5
    true_intercept = 5.0
    noise = rng.normal(0, noise_std, size=n_samples)
    y = true_intercept + true_slope * X[:, 0] + noise
    return X, y
