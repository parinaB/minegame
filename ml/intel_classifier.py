"""Intelligence Reliability Classifier for Operation Dead Drop.

Trains on historical intel reports (data/intel_history.csv) using a strict 3-way
train/validation/test split to prevent data leakage. Scalers and models are fitted
exclusively on the training partition. Cost-sensitive threshold tuning is performed
on validation data, and final unbiased performance is evaluated on an untouched test set.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class IntelClassifier:
    SOURCES = ["SATELLITE", "DRONE", "SIGINT", "INFORMANT"]
    CLAIMS = ["CLEAR", "MINE", "FILE"]
    NUMERICAL_COLS = ["age_hrs", "corroborations", "signal"]

    def __init__(self, c_fp_clear: float = 50.0, c_fn_clear: float = 1.0):
        """
        Args:
            c_fp_clear: Cost penalty for False Positive on CLEAR (fatal step onto mine).
            c_fn_clear: Cost penalty for False Negative on CLEAR (unnecessary detour).
        """
        self.c_fp_clear = c_fp_clear
        self.c_fn_clear = c_fn_clear
        self.model = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
        self.scaler = StandardScaler()
        self.feature_columns: Optional[List[str]] = None
        self.optimal_threshold: float = 0.5
        self.train_metrics: Dict[str, Any] = {}
        self.validation_metrics: Dict[str, Any] = {}
        self.test_metrics: Dict[str, Any] = {}
        self.is_fitted: bool = False

    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extracts engineered features matching the trained feature space.
        
        Strictly excludes ground-truth coordinates or report IDs to prevent data leakage.
        """
        if df.empty:
            return pd.DataFrame(columns=self.feature_columns or [])

        df_feat = pd.DataFrame(index=df.index)

        # Categorical one-hot encoding against fixed known domains
        for s in self.SOURCES:
            df_feat[f"src_{s}"] = (df["source"] == s).astype(float) if "source" in df.columns else 0.0
        for c in self.CLAIMS:
            df_feat[f"claim_{c}"] = (df["claim"] == c).astype(float) if "claim" in df.columns else 0.0

        # Continuous numerical features with safe typecasting and fallback
        for col in self.NUMERICAL_COLS:
            if col in df.columns:
                df_feat[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
            else:
                df_feat[col] = 0.0

        # Domain interaction features
        df_feat["freshness"] = 1.0 / (1.0 + df_feat["age_hrs"])
        df_feat["corrob_x_signal"] = df_feat["corroborations"] * df_feat["signal"]

        return df_feat

    def fit(
        self,
        history_path_or_df: Union[str, pd.DataFrame],
        val_size: float = 0.15,
        test_size: float = 0.15,
        random_state: int = 42,
    ) -> "IntelClassifier":
        """Fits classifier using a rigorous 3-way train/val/test split.
        
        Methodology:
        1. 70% Train, 15% Validation, 15% Test (stratified by target label).
        2. Scaler is fitted ONLY on the training split (zero data leakage).
        3. Model is trained ONLY on the training split.
        4. Optimal cost-sensitive threshold tau* is tuned ONLY on the validation split.
        5. Final unbiased metrics are evaluated on the untouched test split.
        """
        if isinstance(history_path_or_df, str):
            df = pd.read_csv(history_path_or_df)
        else:
            df = history_path_or_df.copy()

        if len(df) < 20 or "accurate" not in df.columns:
            raise ValueError("Insufficient data or missing 'accurate' target column.")

        X_raw = self._extract_features(df)
        self.feature_columns = list(X_raw.columns)
        y = df["accurate"].values.astype(int)

        # 1. Stratified 3-way Split: Train (70%), Val (15%), Test (15%)
        temp_ratio = val_size + test_size  # e.g., 0.30
        X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
            X_raw, y, test_size=temp_ratio, stratify=y, random_state=random_state
        )

        test_ratio_of_temp = test_size / temp_ratio  # 0.15 / 0.30 = 0.50
        X_val_raw, X_test_raw, y_val, y_test = train_test_split(
            X_temp_raw, y_temp, test_size=test_ratio_of_temp, stratify=y_temp, random_state=random_state
        )

        # 2. Fit Scaler ONLY on Training Split (No Data Leakage)
        X_train_scaled = self.scaler.fit_transform(X_train_raw)
        X_val_scaled = self.scaler.transform(X_val_raw)
        X_test_scaled = self.scaler.transform(X_test_raw)

        # 3. Fit Logistic Regression Model on Training Split
        self.model.fit(X_train_scaled, y_train)

        # 4. Predict on Training Split (Training Performance)
        probs_train = self.model.predict_proba(X_train_scaled)[:, 1]
        self.train_metrics = {
            "samples": len(X_train_raw),
            "train_samples": len(X_train_raw),
            "roc_auc": float(roc_auc_score(y_train, probs_train)),
        }

        # 5. Predict on Validation Split & Select Optimal Threshold tau*
        probs_val = self.model.predict_proba(X_val_scaled)[:, 1]
        preds_val_default = (probs_val >= 0.5).astype(int)
        cm_val_default = confusion_matrix(y_val, preds_val_default)

        # Grid search tau* in [0.10, 0.95] minimizing: Cost = C_FP * FP + C_FN * FN
        candidate_thresholds = np.linspace(0.1, 0.95, 86)
        best_cost_val = float("inf")
        best_tau = 0.5

        for tau in candidate_thresholds:
            p = (probs_val >= tau).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_val, p).ravel()
            cost = (self.c_fp_clear * fp) + (self.c_fn_clear * fn)
            if cost < best_cost_val:
                best_cost_val = cost
                best_tau = tau

        self.optimal_threshold = float(best_tau)

        preds_val_tuned = (probs_val >= self.optimal_threshold).astype(int)
        cm_val_tuned = confusion_matrix(y_val, preds_val_tuned)

        self.validation_metrics = {
            "samples": len(X_val_raw),
            "val_samples": len(X_val_raw),
            "roc_auc": float(roc_auc_score(y_val, probs_val)),
            "default_threshold": 0.5,
            "confusion_matrix_default": cm_val_default.tolist(),
            "precision_default": float(precision_score(y_val, preds_val_default, zero_division=0)),
            "recall_default": float(recall_score(y_val, preds_val_default, zero_division=0)),
            "f1_default": float(f1_score(y_val, preds_val_default, zero_division=0)),
            "cost_default": float(self.c_fp_clear * cm_val_default[0, 1] + self.c_fn_clear * cm_val_default[1, 0]),
            "optimal_threshold": self.optimal_threshold,
            "confusion_matrix_tuned": cm_val_tuned.tolist(),
            "precision_tuned": float(precision_score(y_val, preds_val_tuned, zero_division=0)),
            "recall_tuned": float(recall_score(y_val, preds_val_tuned, zero_division=0)),
            "f1_tuned": float(f1_score(y_val, preds_val_tuned, zero_division=0)),
            "cost_tuned": float(best_cost_val),
        }

        # 6. Evaluate on Untouched Test Split (True Generalization Performance)
        probs_test = self.model.predict_proba(X_test_scaled)[:, 1]
        preds_test_default = (probs_test >= 0.5).astype(int)
        cm_test_default = confusion_matrix(y_test, preds_test_default)

        preds_test_tuned = (probs_test >= self.optimal_threshold).astype(int)
        cm_test_tuned = confusion_matrix(y_test, preds_test_tuned)

        cost_test_default = float(self.c_fp_clear * cm_test_default[0, 1] + self.c_fn_clear * cm_test_default[1, 0])
        cost_test_tuned = float(self.c_fp_clear * cm_test_tuned[0, 1] + self.c_fn_clear * cm_test_tuned[1, 0])

        self.test_metrics = {
            "samples": len(X_test_raw),
            "test_samples": len(X_test_raw),
            "roc_auc": float(roc_auc_score(y_test, probs_test)),
            "default_threshold": 0.5,
            "confusion_matrix_default": cm_test_default.tolist(),
            "precision_default": float(precision_score(y_test, preds_test_default, zero_division=0)),
            "recall_default": float(recall_score(y_test, preds_test_default, zero_division=0)),
            "f1_default": float(f1_score(y_test, preds_test_default, zero_division=0)),
            "cost_default": cost_test_default,
            "optimal_threshold": self.optimal_threshold,
            "confusion_matrix_tuned": cm_test_tuned.tolist(),
            "precision_tuned": float(precision_score(y_test, preds_test_tuned, zero_division=0)),
            "recall_tuned": float(recall_score(y_test, preds_test_tuned, zero_division=0)),
            "f1_tuned": float(f1_score(y_test, preds_test_tuned, zero_division=0)),
            "cost_tuned": cost_test_tuned,
        }

        self.is_fitted = True
        return self

    def predict_proba(self, df_live: pd.DataFrame) -> np.ndarray:
        """Predicts probability P(accurate=1) for live tactical reports."""
        if not self.is_fitted:
            raise RuntimeError("IntelClassifier must be fitted before predict_proba.")
        if df_live.empty:
            return np.array([])

        X_raw = self._extract_features(df_live)
        # Ensure all trained columns exist
        for col in self.feature_columns:
            if col not in X_raw.columns:
                X_raw[col] = 0.0
        X_raw = X_raw[self.feature_columns]

        X_scaled = self.scaler.transform(X_raw)
        return self.model.predict_proba(X_scaled)[:, 1]

    def evaluate_live_reports(
        self, df_live: pd.DataFrame, use_cost_threshold: bool = True
    ) -> pd.DataFrame:
        """Evaluates live unlabelled tactical reports.
        
        Applies derived cost threshold tau* to CLEAR claims to prevent fatal false positives,
        and cautious thresholding to MINE claims to track potential hazard zones.
        """
        if df_live.empty:
            df_empty = df_live.copy()
            df_empty["prob_accurate"] = []
            df_empty["is_reliable"] = []
            return df_empty

        df_out = df_live.copy()
        probs = self.predict_proba(df_live)
        df_out["prob_accurate"] = probs

        reliable = []
        for _, row in df_out.iterrows():
            prob = row["prob_accurate"]
            claim = row.get("claim", "CLEAR")

            if claim == "CLEAR":
                # Only trust CLEAR if prob >= derived optimal cost threshold
                thresh = self.optimal_threshold if use_cost_threshold else 0.5
                reliable.append(bool(prob >= thresh))
            elif claim == "MINE":
                # Cautious about mines: moderate probability is noted
                thresh = 0.40 if use_cost_threshold else 0.5
                reliable.append(bool(prob >= thresh))
            else:
                # FILE claim
                thresh = 0.50
                reliable.append(bool(prob >= thresh))

        df_out["is_reliable"] = reliable
        return df_out
