"""Calibrated RF Multilateration Module for Operation Dead Drop.

Trains an inverse path-loss regression model on calibration data (data/ping_calibration.csv)
using strict train/validation splitting, and applies nonlinear least-squares multilateration
across listening posts (maps/<map_name>/listening_posts.csv) to estimate the file coordinates.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


class MultilaterationEstimator:
    def __init__(self):
        self.regressor = LinearRegression()
        self.validation_metrics: Dict[str, Any] = {}
        self.is_fitted: bool = False

    def fit(
        self,
        calibration_path_or_df: Union[str, pd.DataFrame],
        val_size: float = 0.2,
        random_state: int = 42,
    ) -> "MultilaterationEstimator":
        """Fits inverse path loss model: distance = f(strength_dbm, foliage).
        
        Evaluates model on an isolated validation partition to prevent data leakage.
        """
        if isinstance(calibration_path_or_df, str):
            df = pd.read_csv(calibration_path_or_df)
        else:
            df = calibration_path_or_df.copy()

        required = {"strength_dbm", "foliage", "distance"}
        if not required.issubset(df.columns) or len(df) < 10:
            raise ValueError(f"Calibration data must contain columns {required} and >= 10 rows.")

        X = df[["strength_dbm", "foliage"]].values
        y = df["distance"].values

        # Split train / validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=val_size, random_state=random_state
        )

        self.regressor.fit(X_train, y_train)
        preds_val = self.regressor.predict(X_val)

        r2_val = float(r2_score(y_val, preds_val))
        mse_val = float(mean_squared_error(y_val, preds_val))
        rmse_val = float(np.sqrt(mse_val))
        mae_val = float(mean_absolute_error(y_val, preds_val))

        self.validation_metrics = {
            "total_samples": len(df),
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "r2_score": r2_val,
            "mse": mse_val,
            "rmse": rmse_val,
            "mae": mae_val,
            "coefficients": self.regressor.coef_.tolist(),
            "intercept": float(self.regressor.intercept_),
        }
        self.is_fitted = True
        return self

    def predict_distance(self, strength_dbm: float, foliage: float) -> float:
        """Predicts estimated Euclidean distance from RSSI and foliage."""
        if not self.is_fitted:
            raise RuntimeError("MultilaterationEstimator must be fitted before predict_distance.")
        X = np.array([[float(strength_dbm), float(foliage)]])
        dist = float(self.regressor.predict(X)[0])
        # Physical clamp: distance cannot be negative
        return max(0.1, dist)

    def multilaterate(
        self,
        listening_posts_path_or_df: Union[str, pd.DataFrame],
        grid_size: int = 8,
    ) -> Tuple[Tuple[int, int], float, float, np.ndarray]:
        """Performs nonlinear least-squares multilateration over the discrete 8x8 grid.
        
        Handles insufficient or corrupt listening post data gracefully.
        
        Returns:
            best_cell: (row, col) estimated location of the classified file.
            min_error: Float residual sum of squared distance errors (SSE).
            heuristic_confidence: Heuristic score [0.05, 0.95] reflecting fit and spatial margin.
                (NOTE: This is a heuristic score, NOT a calibrated probability).
            likelihood_grid: 8x8 numpy array of normalized spatial probabilities.
        """
        if not self.is_fitted:
            raise RuntimeError("MultilaterationEstimator must be fitted before multilaterating.")

        if isinstance(listening_posts_path_or_df, str):
            try:
                df_lp = pd.read_csv(listening_posts_path_or_df)
            except Exception:
                df_lp = pd.DataFrame()
        else:
            df_lp = listening_posts_path_or_df.copy()

        # Handle empty or insufficient data gracefully (fewer than 3 posts cannot uniquely trilaterate)
        uniform_grid = np.full((grid_size, grid_size), 1.0 / (grid_size * grid_size))
        if df_lp.empty or len(df_lp) < 3 or not {"row", "col", "strength_dbm", "foliage"}.issubset(df_lp.columns):
            center = (grid_size // 2, grid_size // 2)
            return center, float("inf"), 0.0, uniform_grid

        # Compute predicted distances from each listening post
        pred_dists = []
        post_coords = []
        for _, row in df_lp.iterrows():
            d_pred = self.predict_distance(row["strength_dbm"], row["foliage"])
            pred_dists.append(d_pred)
            post_coords.append((float(row["row"]), float(row["col"])))

        pred_dists = np.array(pred_dists)
        post_coords = np.array(post_coords)

        # Search over all discrete grid cells (r in 1..8, c in 1..8)
        errors = np.zeros((grid_size + 1, grid_size + 1))
        best_cell = (1, 1)
        min_error = float("inf")

        for r in range(1, grid_size + 1):
            for c in range(1, grid_size + 1):
                diffs = post_coords - np.array([r, c])
                actual_dists = np.sqrt(np.sum(diffs ** 2, axis=1))
                sse = float(np.sum((actual_dists - pred_dists) ** 2))
                errors[r, c] = sse
                if sse < min_error:
                    min_error = sse
                    best_cell = (r, c)

        # Convert residual errors into normalized spatial likelihoods
        sigma = 1.0
        exp_errors = np.exp(-errors[1:, 1:] / (2.0 * (sigma ** 2)))
        sum_exp = np.sum(exp_errors)
        likelihood_grid = exp_errors / sum_exp if sum_exp > 0 else uniform_grid

        # Heuristic confidence calculation (NOTE: This is a heuristic score, NOT a calibrated probability):
        # 1. Residual quality: how closely the posts match the predicted geometry.
        # Calibration RMSE on validation data is ~0.40 cells; scale 0.75 rewards low-residual fits.
        rmse_posts = np.sqrt(min_error / len(df_lp))
        fit_quality = np.exp(-rmse_posts / 0.75)

        # 2. Uniqueness margin: separation between best cell and second best cell
        flat_errors = np.sort(errors[1:, 1:].flatten())
        if len(flat_errors) >= 2:
            runner_up_error = flat_errors[1]
            margin = (runner_up_error - min_error) / (min_error + 1.0)
            ambiguity_factor = float(np.clip(margin / 0.4, 0.3, 1.0))
        else:
            ambiguity_factor = 0.5

        # Bounded heuristic confidence score [0.05, 0.95]
        heuristic_confidence = float(np.clip(fit_quality * ambiguity_factor, 0.05, 0.95))

        return best_cell, min_error, heuristic_confidence, likelihood_grid
