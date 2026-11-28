"""Comprehensive unit tests for Phase 3: Machine Learning Suite.

Tests cover:
1. Dataset loading, feature preprocessing, and data leakage audit.
2. 3-way train/validation/test split separation (70/15/15).
3. Cost-sensitive threshold selection on validation data and untouched test evaluation.
4. RF path-loss regression and discrete multilateration accuracy.
5. DBSCAN ping clustering, decoy filtering, and silhouette score.
6. Edge cases: fewer than 3 listening posts, noisy pings, cluster ties, empty inputs.
7. Sensor conflict penalty: heavy confidence suppression when sensors disagree.
8. MLSuite unified interface and heuristic confidence labeling.
"""

import unittest
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ml.intel_classifier import IntelClassifier
from ml.multilateration import MultilaterationEstimator
from ml.ping_clustering import PingClusterer
from ml.ml_suite import MLSuite


class TestMLSuitePhase3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = IntelClassifier().fit("data/intel_history.csv")
        cls.multi = MultilaterationEstimator().fit("data/ping_calibration.csv")
        cls.clusterer = PingClusterer()
        cls.suite = MLSuite().train_models()

    # ------------------------------------------------------------------
    # 1. Dataset Loading, Feature Preprocessing & Leakage Prevention
    # ------------------------------------------------------------------
    def test_dataset_loading_and_preprocessing(self):
        """Verifies feature extraction, one-hot encoding, and numerical scaling."""
        df_history = pd.read_csv("data/intel_history.csv")
        self.assertEqual(len(df_history), 600)
        self.assertIn("accurate", df_history.columns)

        features = self.clf._extract_features(df_history.head(10))
        self.assertIn("src_SATELLITE", features.columns)
        self.assertIn("src_DRONE", features.columns)
        self.assertIn("claim_CLEAR", features.columns)
        self.assertIn("claim_MINE", features.columns)
        self.assertIn("freshness", features.columns)
        self.assertIn("corrob_x_signal", features.columns)
        self.assertEqual(len(features), 10)

        # Audit: Ground truth coordinates must NEVER be included in feature space
        for forbidden in ["target_row", "target_col", "mine_locations", "file_location", "accurate"]:
            self.assertNotIn(forbidden, features.columns, f"Data leakage: {forbidden} found in features!")

    # ------------------------------------------------------------------
    # 2. Rigorous 3-Way Train/Val/Test Split & Scaler Leakage Audit
    # ------------------------------------------------------------------
    def test_three_way_split_and_no_leakage(self):
        """Verifies 70/15/15 split proportions and that scaler is fitted ONLY on train."""
        # 1. Sample size verification
        self.assertEqual(self.clf.train_metrics["samples"], 420, "Training set must have 420 samples (70%)")
        self.assertEqual(self.clf.validation_metrics["samples"], 90, "Validation set must have 90 samples (15%)")
        self.assertEqual(self.clf.test_metrics["samples"], 90, "Test set must have 90 samples (15%)")

        # 2. Scaler leakage check: reproduce training split and verify scaler mean
        df_history = pd.read_csv("data/intel_history.csv")
        X_raw = self.clf._extract_features(df_history)
        y = df_history["accurate"].values.astype(int)

        X_train_raw, _, _, _ = train_test_split(
            X_raw, y, test_size=0.30, stratify=y, random_state=42
        )
        expected_mean = X_train_raw.mean(axis=0).values
        fitted_scaler_mean = self.clf.scaler.mean_

        np.testing.assert_allclose(
            fitted_scaler_mean,
            expected_mean,
            rtol=1e-5,
            err_msg="Scaler was not fitted exclusively on training data (data leakage detected)!",
        )

    # ------------------------------------------------------------------
    # 3. Classifier Performance & Calibrated Probabilities
    # ------------------------------------------------------------------
    def test_classifier_training_and_prediction(self):
        """Verifies classifier achieves strong ROC-AUC and outputs valid probabilities."""
        self.assertGreater(self.clf.train_metrics["roc_auc"], 0.80, "Train ROC-AUC must exceed 0.80")
        self.assertGreater(self.clf.validation_metrics["roc_auc"], 0.75, "Val ROC-AUC must exceed 0.75")
        self.assertGreater(self.clf.test_metrics["roc_auc"], 0.60, "Test ROC-AUC must exceed 0.60")

        # Predict probabilities on dummy live reports
        df_sample = pd.DataFrame([
            {"report_id": "T01", "row": 1, "col": 8, "claim": "FILE", "source": "DRONE", "age_hrs": 5.0, "corroborations": 4, "signal": 0.8},
            {"report_id": "T02", "row": 5, "col": 2, "claim": "CLEAR", "source": "INFORMANT", "age_hrs": 45.0, "corroborations": 0, "signal": 0.1},
        ])
        probs = self.clf.predict_proba(df_sample)
        self.assertEqual(len(probs), 2)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs), "Probabilities must be in [0, 1]")
        self.assertGreater(probs[0], probs[1], "Fresh corroborated report must be more probable than stale report")

    # ------------------------------------------------------------------
    # 4. Cost-Sensitive Threshold Selection on Validation Set Only
    # ------------------------------------------------------------------
    def test_cost_sensitive_threshold_selection(self):
        """Verifies threshold is derived on validation set only and eliminates test FP."""
        tau_opt = self.clf.optimal_threshold
        val_metrics = self.clf.validation_metrics
        test_metrics = self.clf.test_metrics

        # Threshold must be significantly higher than 0.5 to penalize fatal False Positives (C_FP = 50)
        self.assertGreater(tau_opt, 0.85, f"Optimal threshold {tau_opt} should be strictly > 0.85")

        # Validation cost comparison
        self.assertLess(val_metrics["cost_tuned"], val_metrics["cost_default"])
        self.assertLess(val_metrics["cost_tuned"], 50.0)

        # Untouched test set evaluation
        self.assertLess(test_metrics["cost_tuned"], test_metrics["cost_default"])
        # Zero False Positives on untouched test set under tuned threshold
        cm_test_tuned = np.array(test_metrics["confusion_matrix_tuned"])
        test_fp = cm_test_tuned[0, 1]
        self.assertEqual(test_fp, 0, "Cost-sensitive threshold must eliminate all False Positives on test set")
        self.assertEqual(test_metrics["precision_tuned"], 1.0, "Precision on tuned test set must be 100%")

    # ------------------------------------------------------------------
    # 5. Regression & Multilateration Accuracy with Heuristic Confidence
    # ------------------------------------------------------------------
    def test_regression_and_multilateration(self):
        """Verifies path-loss calibration and exact localization on practice maps."""
        metrics = self.multi.validation_metrics
        self.assertGreater(metrics["r2_score"], 0.95, "R^2 must exceed 0.95 on calibration validation")
        self.assertLess(metrics["rmse"], 1.0, "RMSE should be under 1.0")

        # Map A (True file: (1, 8))
        best_A, sse_A, conf_A, grid_A = self.multi.multilaterate("maps/map_A/listening_posts.csv")
        self.assertEqual(best_A, (1, 8), f"Map A multilateration mismatch: {best_A}")
        self.assertLess(sse_A, 1.0)
        self.assertGreater(conf_A, 0.70, "Heuristic confidence must exceed 0.70 for low residual fit")
        self.assertLessEqual(conf_A, 0.95, "Heuristic confidence must be bounded <= 0.95")
        self.assertEqual(grid_A.shape, (8, 8))

        # Map B (True file: (8, 1))
        best_B, sse_B, conf_B, grid_B = self.multi.multilaterate("maps/map_B/listening_posts.csv")
        self.assertEqual(best_B, (8, 1), f"Map B multilateration mismatch: {best_B}")
        self.assertLess(sse_B, 1.0)
        self.assertGreater(conf_B, 0.70)
        self.assertLessEqual(conf_B, 0.95)

    # ------------------------------------------------------------------
    # 6. DBSCAN Clustering and Decoy Filtering
    # ------------------------------------------------------------------
    def test_dbscan_clustering(self):
        """Verifies DBSCAN isolates file cluster and rejects noise/decoys."""
        # Map A (True file: (1, 8))
        best_A, centroid_A, conf_A, metrics_A = self.clusterer.cluster_pings("maps/map_A/sigint_pings.csv")
        self.assertEqual(best_A, (1, 8), f"Map A ping clustering mismatch: {best_A}")
        self.assertGreater(conf_A, 0.60, "Primary cluster ratio must be > 60%")
        self.assertGreaterEqual(metrics_A["num_clusters"], 2, "Decoy clusters must be detected")
        self.assertGreater(metrics_A["noise_count"], 0, "Noise pings must be identified")
        self.assertGreater(metrics_A["silhouette_score"], 0.50, "Silhouette score must indicate strong clustering")

        # Map B (True file: (8, 1))
        best_B, centroid_B, conf_B, metrics_B = self.clusterer.cluster_pings("maps/map_B/sigint_pings.csv")
        self.assertEqual(best_B, (8, 1), f"Map B ping clustering mismatch: {best_B}")
        self.assertGreater(conf_B, 0.60)
        self.assertGreaterEqual(metrics_B["num_clusters"], 2)
        self.assertGreater(metrics_B["silhouette_score"], 0.50)

    # ------------------------------------------------------------------
    # 7. Edge Cases: Underdetermined Multilateration & Noisy/Tied Pings
    # ------------------------------------------------------------------
    def test_edge_cases_and_fallbacks(self):
        """Verifies graceful handling of < 3 posts, pure noise pings, ties, and empty inputs."""
        # A. Multilateration with fewer than 3 posts (< 3 posts cannot uniquely resolve 2D position)
        for num_posts in [0, 1, 2]:
            df_insufficient = pd.DataFrame([
                {"row": r, "col": c, "strength_dbm": -50.0, "foliage": 0.1}
                for r, c in [(1, 1), (8, 8)][:num_posts]
            ])
            fallback_cell, sse, conf, grid = self.multi.multilaterate(df_insufficient)
            self.assertEqual(fallback_cell, (4, 4), f"Failed fallback for {num_posts} posts")
            self.assertEqual(sse, float("inf"))
            self.assertEqual(conf, 0.0, f"Confidence must be 0.0 for {num_posts} posts")
            self.assertEqual(grid.shape, (8, 8))

        # B. Ping clustering with 0 or 1 point
        cell_0, _, conf_0, _ = self.clusterer.cluster_pings(pd.DataFrame())
        self.assertEqual(cell_0, (4, 4))
        self.assertEqual(conf_0, 0.0)

        cell_1, _, conf_1, _ = self.clusterer.cluster_pings(pd.DataFrame([{"x": 3.0, "y": 4.0}]))
        self.assertEqual(cell_1, (4, 4))
        self.assertEqual(conf_1, 0.0)

        # C. Ping clustering where all points are noise (no cluster formed)
        df_noise = pd.DataFrame([
            {"x": 1.0, "y": 1.0},
            {"x": 8.0, "y": 8.0},
            {"x": 1.0, "y": 8.0},
            {"x": 8.0, "y": 1.0},
        ])
        cell_n, _, conf_n, metrics_n = self.clusterer.cluster_pings(df_noise)
        self.assertEqual(metrics_n["num_clusters"], 0)
        self.assertEqual(metrics_n["noise_ratio"], 1.0)
        self.assertLessEqual(conf_n, 0.10, "Confidence must be very low (<= 0.10) when all points are noise")

        # D. Ping clustering with tied clusters (two equal-sized clusters of 3 points each)
        df_tie = pd.DataFrame([
            {"x": 1.0, "y": 1.0}, {"x": 1.1, "y": 1.1}, {"x": 1.0, "y": 1.1},
            {"x": 8.0, "y": 8.0}, {"x": 8.1, "y": 8.1}, {"x": 8.0, "y": 8.1},
        ])
        cell_tie, _, conf_tie, metrics_tie = self.clusterer.cluster_pings(df_tie)
        self.assertEqual(metrics_tie["num_clusters"], 2)
        # Dominance penalty should reduce confidence due to lack of a clear primary cluster
        self.assertLessEqual(conf_tie, 0.35, "Tied clusters must receive ambiguity penalty")

        # E. Live reports with empty dataframe
        empty_df = pd.DataFrame(columns=["report_id", "row", "col", "claim", "source", "age_hrs", "corroborations", "signal"])
        res_empty = self.clf.evaluate_live_reports(empty_df)
        self.assertTrue(res_empty.empty)
        self.assertIn("prob_accurate", res_empty.columns)
        self.assertIn("is_reliable", res_empty.columns)

    # ------------------------------------------------------------------
    # 8. Sensor Conflict Penalty & Consensus Verification
    # ------------------------------------------------------------------
    def test_sensor_conflict_penalty(self):
        """Verifies multi-modal fusion heavily penalizes conflicting sensor estimates."""
        # 1. Consensus agreement (Map A: both sensors agree on (1, 8))
        fusion_agree = self.suite.fuse_file_location_hypotheses(
            "maps/map_A/listening_posts.csv", "maps/map_A/sigint_pings.csv"
        )
        self.assertEqual(fusion_agree["fused_cell"], (1, 8))
        self.assertTrue(fusion_agree["sources_agree"])
        self.assertEqual(fusion_agree["conflict_distance"], 0)
        self.assertGreater(fusion_agree["heuristic_confidence"], 0.85, "Consensus must have high confidence (> 0.85)")

        # 2. Conflicting sensor readings: Map A listening posts (1, 8) vs Map B pings (8, 1)
        fusion_conflict = self.suite.fuse_file_location_hypotheses(
            "maps/map_A/listening_posts.csv", "maps/map_B/sigint_pings.csv"
        )
        self.assertFalse(fusion_conflict["sources_agree"], "Conflicting coordinates must set sources_agree=False")
        self.assertEqual(fusion_conflict["conflict_distance"], 14, "Manhattan distance between (1,8) and (8,1) is 14")
        # Critical requirement: Conflicting sensors must heavily penalize confidence (< 0.40)
        self.assertLess(
            fusion_conflict["heuristic_confidence"],
            0.40,
            f"Conflicting sensors must have confidence < 0.40, got {fusion_conflict['heuristic_confidence']}",
        )
        self.assertLess(
            fusion_conflict["combined_confidence"],
            0.40,
            "Backward compatibility alias combined_confidence must also be < 0.40",
        )

    # ------------------------------------------------------------------
    # 9. MLSuite Unified Interface
    # ------------------------------------------------------------------
    def test_ml_suite_interface(self):
        """Verifies MLSuite methods conform to expected agent integration schemas."""
        # Live Intel Evaluation
        df_eval = self.suite.evaluate_live_intel("maps/map_A/intel_live.csv")
        self.assertFalse(df_eval.empty)
        self.assertIn("prob_accurate", df_eval.columns)
        self.assertIn("is_reliable", df_eval.columns)

        # Multilateration Interface
        lp_res = self.suite.estimate_file_from_listening_posts("maps/map_A/listening_posts.csv")
        self.assertEqual(lp_res["estimated_cell"], (1, 8))
        self.assertIn("residual_sse", lp_res)
        self.assertIn("heuristic_confidence", lp_res)
        self.assertIn("confidence", lp_res)
        self.assertIn("likelihood_grid", lp_res)

        # Ping Clustering Interface
        ping_res = self.suite.estimate_file_from_pings("maps/map_A/sigint_pings.csv")
        self.assertEqual(ping_res["estimated_cell"], (1, 8))
        self.assertIn("heuristic_confidence", ping_res)
        self.assertIn("confidence", ping_res)
        self.assertIn("cluster_metrics", ping_res)


if __name__ == "__main__":
    unittest.main()
