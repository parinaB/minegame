"""SIGINT Ping Clustering Module for Operation Dead Drop.

Applies Density-Based Spatial Clustering of Applications with Noise (DBSCAN)
on intercepted RF pings (maps/<map_name>/sigint_pings.csv) to isolate the true
file transmitter cluster from decoy/noise transmissions.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score


class PingClusterer:
    def __init__(self, eps: float = 1.5, min_samples: int = 3):
        """
        Args:
            eps: Maximum distance between two samples for one to be considered in neighbourhood.
            min_samples: Number of samples in a neighbourhood for a point to be considered core.
        """
        self.eps = eps
        self.min_samples = min_samples

    def cluster_pings(
        self,
        pings_path_or_df: Union[str, pd.DataFrame],
        grid_size: int = 8,
    ) -> Tuple[Tuple[int, int], Tuple[float, float], float, Dict[str, Any]]:
        """Clusters 2D RF pings and estimates the file emitter coordinates.
        
        Handles empty, sparse, or noisy data gracefully.
        
        Returns:
            best_cell: (row, col) estimated discrete grid position.
            primary_centroid: (mean_row, mean_col) continuous centroid.
            confidence: Ratio of primary cluster points to total pings.
            metrics: Dict containing cluster counts, decoy sizes, noise ratio, and silhouette score.
        """
        if isinstance(pings_path_or_df, str):
            try:
                df = pd.read_csv(pings_path_or_df)
            except Exception:
                df = pd.DataFrame()
        else:
            df = pings_path_or_df.copy()

        # Handle empty or insufficient data gracefully
        if df.empty or len(df) < self.min_samples or not {"x", "y"}.issubset(df.columns):
            center = (grid_size // 2, grid_size // 2)
            metrics = {
                "total_pings": len(df),
                "num_clusters": 0,
                "noise_count": len(df),
                "noise_ratio": 1.0,
                "silhouette_score": None,
                "clusters": {},
            }
            return center, (float(center[0]), float(center[1])), 0.0, metrics

        # In sigint_pings.csv: x corresponds to column, y corresponds to row
        coords = df[["y", "x"]].values.astype(float)  # [row, col] format

        db = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit(coords)
        labels = db.labels_
        df["cluster"] = labels

        unique_clusters = [c for c in sorted(set(labels)) if c != -1]
        noise_count = int(np.sum(labels == -1))
        noise_ratio = float(noise_count / len(df))

        # Compute silhouette score if at least 2 distinct non-noise clusters exist or 1 cluster + noise
        n_unique_labels = len(set(labels))
        sil_score = None
        if 1 < n_unique_labels < len(df):
            try:
                sil_score = float(silhouette_score(coords, labels))
            except Exception:
                sil_score = None

        cluster_summary = {}

        # If no dense cluster was formed (all noise), fall back to median with low confidence (0.05)
        if not unique_clusters:
            med_r = float(np.median(coords[:, 0]))
            med_c = float(np.median(coords[:, 1]))
            r_clamped = int(np.clip(round(med_r), 1, grid_size))
            c_clamped = int(np.clip(round(med_c), 1, grid_size))
            metrics = {
                "total_pings": len(df),
                "num_clusters": 0,
                "primary_cluster_id": -1,
                "primary_cluster_size": 0,
                "noise_count": noise_count,
                "noise_ratio": noise_ratio,
                "silhouette_score": sil_score,
                "clusters": {},
            }
            return (r_clamped, c_clamped), (med_r, med_c), 0.05, metrics

        # Identify primary cluster (highest density / count)
        primary_id = -1
        max_size = 0

        for cid in unique_clusters:
            sub = df[df["cluster"] == cid]
            size = len(sub)
            mean_row = float(sub["y"].mean())
            mean_col = float(sub["x"].mean())
            med_row = float(sub["y"].median())
            med_col = float(sub["x"].median())

            cluster_summary[int(cid)] = {
                "size": size,
                "ratio": float(size / len(df)),
                "mean_row": mean_row,
                "mean_col": mean_col,
                "median_row": med_row,
                "median_col": med_col,
            }
            if size > max_size:
                max_size = size
                primary_id = cid

        primary = cluster_summary[primary_id]
        best_row = int(np.clip(round(primary["median_row"]), 1, grid_size))
        best_col = int(np.clip(round(primary["median_col"]), 1, grid_size))

        # Heuristic confidence calculation (NOTE: Heuristic score, NOT a calibrated probability):
        # 1. Base ratio: fraction of total intercepted pings belonging to primary cluster.
        # 2. Dominance penalty: penalizes ambiguity if runner-up decoy cluster is nearly as large.
        cluster_sizes = sorted([c["size"] for c in cluster_summary.values()], reverse=True)
        if len(cluster_sizes) >= 2:
            runner_up_size = cluster_sizes[1]
            dominance_factor = (max_size - runner_up_size) / max_size
            ambiguity_penalty = 0.5 + 0.5 * dominance_factor
        else:
            ambiguity_penalty = 1.0

        raw_ratio = float(max_size / len(df))
        heuristic_confidence = float(np.clip(raw_ratio * ambiguity_penalty, 0.05, 0.95))

        metrics = {
            "total_pings": len(df),
            "num_clusters": len(unique_clusters),
            "primary_cluster_id": int(primary_id),
            "primary_cluster_size": max_size,
            "noise_count": noise_count,
            "noise_ratio": noise_ratio,
            "silhouette_score": sil_score,
            "clusters": cluster_summary,
        }

        return (
            (best_row, best_col),
            (primary["mean_row"], primary["mean_col"]),
            heuristic_confidence,
            metrics,
        )
