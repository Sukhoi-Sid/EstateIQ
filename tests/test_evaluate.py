"""Tests for Phase 5 metric and evaluation-status reporting."""

from pathlib import Path
import sys
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from house_price_prediction.evaluate import (  # noqa: E402
    _regression_metrics,
    _systematic_error_summary,
    _unavailable_final_holdout_report,
)


class EvaluationReportingTests(unittest.TestCase):
    def test_metrics_use_original_scale_and_clip_only_for_rmsle(self) -> None:
        actual = np.array([10.0, 20.0])
        predicted = np.array([-5.0, 25.0])

        metrics = _regression_metrics(actual, predicted)

        self.assertEqual(metrics["mae"], 10.0)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(125.0))
        self.assertTrue(np.isfinite(metrics["r2"]))
        self.assertGreaterEqual(metrics["rmsle"], 0.0)

    def test_final_holdout_is_explicitly_unavailable(self) -> None:
        report = _unavailable_final_holdout_report("Independent labels are missing.")

        self.assertEqual(report["status"], "unavailable")
        self.assertIsNone(report["metrics"])
        self.assertIn("Independent labels", report["reason"])

    def test_error_summary_reports_residual_direction(self) -> None:
        actual = np.array([100, 200, 300, 400, 500], dtype=float)
        predicted = actual - 10

        summary = _systematic_error_summary(actual, predicted)

        self.assertEqual(summary["mean_residual"], 10.0)
        self.assertEqual(summary["underprediction_fraction"], 1.0)
        self.assertEqual(len(summary["by_actual_price_quintile"]), 5)


if __name__ == "__main__":
    unittest.main()
