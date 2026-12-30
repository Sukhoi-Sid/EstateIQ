"""API integration tests using the project's serialized model and real reports."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import backend.main as api_module
from backend.main import REPORT_PATH, app


class EstateIQApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        cls.model_info = cls.client.get("/api/model-info").json()

    def valid_payload(self) -> dict[str, object]:
        defaults = self.model_info["form_defaults"]
        return {
            "country_code": "US",
            "overall_quality": defaults["overall_quality"],
            "overall_condition": defaults["overall_condition"],
            "living_area": defaults["living_area"],
            "basement_area": defaults["basement_area"],
            "lot_area": defaults["lot_area"],
            "bedrooms": defaults["bedrooms"],
            "full_bath": defaults["full_bath"],
            "half_bath": defaults["half_bath"],
            "garage_capacity": defaults["garage_capacity"],
            "garage_area": defaults["garage_area"],
            "year_built": defaults["year_built"],
            "year_remodeled": defaults["year_remodeled"],
            "year_sold": defaults["year_sold"],
            "fireplaces": defaults["fireplaces"],
            "ms_subclass": defaults["ms_subclass"],
            "neighborhood": defaults["neighborhood"],
            "house_style": defaults["house_style"],
            "building_type": defaults["building_type"],
            "kitchen_quality": defaults["kitchen_quality"],
            "lot_shape": defaults["lot_shape"],
            "central_air": defaults["central_air"],
            "garage_type": defaults["garage_type"],
            "basement_quality": defaults["basement_quality"],
        }

    def test_health_and_model_info_report_real_artifacts(self) -> None:
        health = self.client.get("/api/health")
        info = self.model_info

        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["model_loaded"])
        self.assertEqual(info["dataset"]["rows"], 1460)
        self.assertEqual(info["dataset"]["predictor_count"], 80)
        self.assertEqual(info["model"]["selected_algorithm"], "HistGradientBoosting")
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(
            info["metrics"],
            report["tuned_cross_validation"]["metrics_on_out_of_fold_predictions"],
        )
        self.assertEqual(info["final_holdout"]["status"], "unavailable")
        self.assertIsNone(info["final_holdout"]["metrics"])
        self.assertEqual(len(info["comparison"]), 8)
        self.assertEqual(
            info["available_algorithms"],
            [entry["model"] for entry in info["comparison"]],
        )
        self.assertGreater(info["feature_importance"][0]["importance_mean"], 0)
        self.assertEqual(
            len(info["diagnostics"]["actual_vs_predicted_by_quintile"]), 5
        )
        self.assertEqual(
            info["diagnostics"]["actual_vs_predicted_by_quintile"][0]["count"],
            295,
        )
        self.assertEqual(
            info["diagnostics"]["residual_summary"]["definition"],
            "actual SalePrice minus out-of-fold prediction",
        )
        self.assertIn("not final test", info["diagnostics"]["source"])

    def test_valid_request_returns_finite_prediction_from_saved_model(self) -> None:
        response = self.client.post("/api/predict", json=self.valid_payload())

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertGreater(result["prediction_usd"], 0)
        self.assertEqual(result["currency"], "USD")
        self.assertEqual(result["country_code"], "US")
        self.assertEqual(result["selected_model"], "HistGradientBoosting")
        self.assertFalse(result["is_official_valuation"])

    def test_unseen_neighborhood_is_supported_by_existing_preprocessor(self) -> None:
        payload = self.valid_payload()
        payload["neighborhood"] = "Other / not listed"
        response = self.client.post("/api/predict", json=payload)

        self.assertEqual(response.status_code, 200, response.text)
        self.assertGreater(response.json()["prediction_usd"], 0)

    def test_invalid_area_and_structural_inputs_return_helpful_errors(self) -> None:
        invalid_area = self.valid_payload()
        invalid_area["living_area"] = 0
        response = self.client.post("/api/predict", json=invalid_area)
        self.assertEqual(response.status_code, 422)

        inconsistent_garage = self.valid_payload()
        inconsistent_garage["garage_capacity"] = 0
        response = self.client.post("/api/predict", json=inconsistent_garage)
        self.assertEqual(response.status_code, 422)
        self.assertIn("garage type", response.json()["detail"].lower())

    def test_unlisted_category_is_rejected_with_specific_field_message(self) -> None:
        payload = self.valid_payload()
        payload["neighborhood"] = "Not a training category"
        response = self.client.post("/api/predict", json=payload)

        self.assertEqual(response.status_code, 422)
        self.assertIn("Neighborhood", response.json()["detail"])

    def test_country_code_is_rejected_by_us_only_prediction_contract(self) -> None:
        payload = self.valid_payload()
        payload["country_code"] = "IN"
        response = self.client.post("/api/predict", json=payload)

        self.assertEqual(response.status_code, 422)

    def test_country_code_is_required(self) -> None:
        payload = self.valid_payload()
        del payload["country_code"]

        response = self.client.post("/api/predict", json=payload)

        self.assertEqual(response.status_code, 422)

    def test_missing_model_returns_safe_error_without_server_path(self) -> None:
        missing_path = Path("C:/private/houseprice/models/missing.joblib")
        api_module._load_resources.cache_clear()
        try:
            with patch.object(api_module, "MODEL_PATH", missing_path):
                response = self.client.get("/api/health")
        finally:
            api_module._load_resources.cache_clear()

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"],
            "EstateIQ model resources are unavailable. Please try again later.",
        )
        self.assertNotIn(str(missing_path), response.text)

    def test_cors_is_limited_to_local_frontend_origin(self) -> None:
        response = self.client.options(
            "/api/predict",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers["access-control-allow-origin"],
            "http://localhost:5173",
        )
        blocked = self.client.options(
            "/api/predict",
            headers={
                "Origin": "https://example.invalid",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertNotIn("access-control-allow-origin", blocked.headers)


if __name__ == "__main__":
    unittest.main()
