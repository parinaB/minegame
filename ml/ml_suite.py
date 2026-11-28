"""ML Integration Interface for Operation Dead Drop.

Provides a unified interface for the navigation agent to consume:
- Live intelligence reliability predictions (cost-thresholded).
- Listening-post distance estimation and multilateration.
- SIGINT ping DBSCAN clustering and decoy identification.
- Multi-modal file location fusion with confidence scores.

Strictly preserves separation of ML probabilistic priors from deductive logical facts.
"""

import os
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd

from .intel_classifier import IntelClassifier
from .multilateration import MultilaterationEstimator
from .ping_clustering import PingClusterer


class MLSuite:
    """Unified Machine Learning Suite for tactical reconnaissance and geolocation."""

    def __init__(self, c_fp_clear: float = 50.0, c_fn_clear: float = 1.0):
        self.intel_classifier = IntelClassifier(c_fp_clear=c_fp_clear, c_fn_clear=c_fn_clear)
        self.multilateration = MultilaterationEstimator()
        self.ping_clusterer = PingClusterer()
        self.is_trained: bool = False

    def train_models(
        self,
        intel_history_path: str = "data/intel_history.csv",
        ping_calibration_path: str = "data/ping_calibration.csv",
    ) -> "MLSuite":
        """Fits both the IntelClassifier and MultilaterationEstimator models."""
        self.intel_classifier.fit(intel_history_path)
        self.multilateration.fit(ping_calibration_path)
        self.is_trained = True
        return self

    def evaluate_live_intel(
        self, live_intel_path_or_df: Union[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """Evaluates tactical intel reports and tags reliable claims."""
        if not self.is_trained:
            raise RuntimeError("MLSuite must be trained before evaluating live intel.")

        if isinstance(live_intel_path_or_df, str):
            if not os.path.exists(live_intel_path_or_df):
                return pd.DataFrame()
            df = pd.read_csv(live_intel_path_or_df)
        else:
            df = live_intel_path_or_df.copy()

        return self.intel_classifier.evaluate_live_reports(df, use_cost_threshold=True)

    def estimate_file_from_listening_posts(
        self, listening_posts_path_or_df: Union[str, pd.DataFrame]
    ) -> Dict[str, Any]:
        """Runs RF multilateration to localize the classified document."""
        if not self.is_trained:
            raise RuntimeError("MLSuite must be trained before estimating file location.")

        best_cell, sse, conf, likelihood_grid = self.multilateration.multilaterate(
            listening_posts_path_or_df
        )
        return {
            "estimated_cell": best_cell,
            "residual_sse": sse,
            "heuristic_confidence": conf,
            "confidence": conf,  # backward compatibility alias
            "likelihood_grid": likelihood_grid,
        }

    def estimate_file_from_pings(
        self, pings_path_or_df: Union[str, pd.DataFrame]
    ) -> Dict[str, Any]:
        """Runs DBSCAN density clustering on intercepted pings."""
        best_cell, centroid, conf, metrics = self.ping_clusterer.cluster_pings(
            pings_path_or_df
        )
        return {
            "estimated_cell": best_cell,
            "centroid": centroid,
            "heuristic_confidence": conf,
            "confidence": conf,  # backward compatibility alias
            "cluster_metrics": metrics,
        }

    def fuse_file_location_hypotheses(
        self,
        listening_posts_path_or_df: Union[str, pd.DataFrame],
        pings_path_or_df: Union[str, pd.DataFrame],
    ) -> Dict[str, Any]:
        """Combines Multilateration and DBSCAN clustering into a single consensus belief.

        Applies spatial distance penalty if sensor estimates conflict to prevent artificial
        confidence inflation.

        Returns:
            fused_cell: Consensus (row, col) coordinates of the classified file.
            heuristic_confidence: Float score [0.05, 0.99] reflecting consensus fit.
            combined_confidence: Alias for heuristic_confidence.
            sources_agree: Boolean indicating whether multilateration and clustering match.
            conflict_distance: Manhattan distance between individual sensor estimates.
            multilateration: Dict of multilateration results.
            ping_clustering: Dict of ping clustering results.
        """
        lp_res = self.estimate_file_from_listening_posts(listening_posts_path_or_df)
        ping_res = self.estimate_file_from_pings(pings_path_or_df)

        lp_cell = lp_res["estimated_cell"]
        lp_conf = lp_res["heuristic_confidence"]

        ping_cell = ping_res["estimated_cell"]
        ping_conf = ping_res["heuristic_confidence"]

        sources_agree = bool(lp_cell == ping_cell)
        manhattan_dist = abs(lp_cell[0] - ping_cell[0]) + abs(lp_cell[1] - ping_cell[1])

        if sources_agree:
            fused_cell = lp_cell
            # High confidence if both sensors independently converge on the same cell
            combined_conf = float(np.clip(1.0 - (1.0 - lp_conf) * (1.0 - ping_conf), 0.70, 0.99))
        else:
            # When sensors conflict, choose the candidate with higher confidence,
            # but penalize confidence proportionally to their spatial separation.
            if lp_conf >= ping_conf:
                fused_cell = lp_cell
                base_conf = lp_conf
            else:
                fused_cell = ping_cell
                base_conf = ping_conf

            # Conflict penalty: severe reduction for far-apart locations
            conflict_penalty = 1.0 / (1.0 + 0.5 * manhattan_dist)
            combined_conf = float(np.clip(base_conf * conflict_penalty, 0.05, 0.95))

        return {
            "fused_cell": fused_cell,
            "heuristic_confidence": combined_conf,
            "combined_confidence": combined_conf,
            "sources_agree": sources_agree,
            "conflict_distance": manhattan_dist,
            "multilateration": lp_res,
            "ping_clustering": ping_res,
        }
