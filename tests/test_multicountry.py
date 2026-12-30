"""Integration tests for the multi-country registry, routing, and trained models."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from backend.main import app


class MultiCountryApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        cls.countries_resp = cls.client.get("/api/countries").json()
        cls.countries_by_code = {
            c["code"]: c for c in cls.countries_resp["countries"]
        }

    def test_countries_endpoint_reports_real_availability(self) -> None:
        self.assertEqual(self.countries_resp["total_count"], 10)
        self.assertEqual(self.countries_resp["supported_count"], 7)
        for code in ("US", "SG", "FR", "GB", "AU", "IN", "AE"):
            self.assertTrue(self.countries_by_code[code]["model_available"], code)
            self.assertEqual(self.countries_by_code[code]["status"], "available")
            self.assertIsNotNone(self.countries_by_code[code]["metrics_summary"])
        for code in ("CA", "DE", "JP"):
            self.assertFalse(self.countries_by_code[code]["model_available"], code)
            self.assertEqual(self.countries_by_code[code]["status"], "coming_soon")
            self.assertIsNone(self.countries_by_code[code]["metrics_summary"])
            self.assertTrue(self.countries_by_code[code]["unavailable_reason"])

    def test_every_supported_country_predicts_genuinely_in_local_currency(self) -> None:
        expected_currencies = {
            "US": "USD",
            "SG": "SGD",
            "FR": "EUR",
            "GB": "GBP",
            "AU": "AUD",
            "IN": "INR",
            "AE": "AED",
        }
        for code, currency in expected_currencies.items():
            info_resp = self.client.get(f"/api/model-info?country={code}")
            self.assertEqual(info_resp.status_code, 200, f"{code}: {info_resp.text}")
            info = info_resp.json()
            self.assertEqual(info["currency"], currency)
            self.assertGreater(info["dataset"]["rows"], 1000)
            self.assertGreater(len(info["comparison"]), 0)
            self.assertGreater(len(info["feature_importance"]), 0)

            pred_resp = self.client.post(
                "/api/predict",
                json={
                    "country_code": code,
                    "area_unit": info["native_area_unit"],
                    "features": info["form_defaults"],
                },
            )
            self.assertEqual(pred_resp.status_code, 200, f"{code}: {pred_resp.text}")
            pred = pred_resp.json()
            self.assertEqual(pred["country_code"], code)
            self.assertEqual(pred["currency"], currency)
            self.assertGreater(pred["prediction"], 0)
            self.assertFalse(pred["is_official_valuation"])
            if code != "US":
                self.assertNotIn("prediction_usd", pred)

    def test_area_unit_conversion_yields_identical_predictions(self) -> None:
        info = self.client.get("/api/model-info?country=SG").json()
        defaults = dict(info["form_defaults"])
        sqm_value = 93.0
        sqft_value = sqm_value * 10.763910416709722

        r_sqm = self.client.post(
            "/api/predict",
            json={
                "country_code": "SG",
                "area_unit": "sqm",
                "features": {**defaults, "floor_area_sqm": sqm_value},
            },
        )
        r_sqft = self.client.post(
            "/api/predict",
            json={
                "country_code": "SG",
                "area_unit": "sqft",
                "features": {**defaults, "floor_area_sqm": sqft_value},
            },
        )
        self.assertEqual(r_sqm.status_code, 200)
        self.assertEqual(r_sqft.status_code, 200)
        self.assertAlmostEqual(
            r_sqm.json()["prediction"],
            r_sqft.json()["prediction"],
            places=2,
        )

    def test_coming_soon_countries_are_rejected_with_clear_422(self) -> None:
        for code in ("CA", "DE", "JP"):
            info_resp = self.client.get(f"/api/model-info?country={code}")
            self.assertEqual(info_resp.status_code, 404)
            pred_resp = self.client.post(
                "/api/predict",
                json={"country_code": code, "features": {}},
            )
            self.assertEqual(pred_resp.status_code, 422)
            self.assertIn("detail", pred_resp.json())

    def test_country_specific_validation_rejects_bad_inputs(self) -> None:
        info = self.client.get("/api/model-info?country=IN").json()
        bad_features = dict(info["form_defaults"])
        bad_features["location"] = "NonExistentCity"
        r = self.client.post(
            "/api/predict",
            json={"country_code": "IN", "area_unit": "sqft", "features": bad_features},
        )
        self.assertEqual(r.status_code, 422)

        missing_area = dict(info["form_defaults"])
        del missing_area["total_sqft"]
        r2 = self.client.post(
            "/api/predict",
            json={"country_code": "IN", "area_unit": "sqft", "features": missing_area},
        )
        self.assertEqual(r2.status_code, 422)


if __name__ == "__main__":
    unittest.main()
