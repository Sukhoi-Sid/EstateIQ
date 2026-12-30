"""Headless integration checks for the real Streamlit prediction application."""

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "app.py"


class StreamlitApplicationTests(unittest.TestCase):
    def open_prediction_page(self) -> AppTest:
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        app.radio(key="navigation").set_value("Predict").run()
        self.assertEqual(len(app.exception), 0)
        return app

    def submit(self, app: AppTest) -> AppTest:
        app.button(key="predict_submit").click().run()
        self.assertEqual(len(app.exception), 0)
        return app

    def test_overview_and_model_information_render_with_real_artifacts(self) -> None:
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        self.assertIn("EstateIQ", [element.value for element in app.title])
        self.assertEqual(len(app.exception), 0)

        app.radio(key="navigation").set_value("Model information").run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Final holdout: unavailable" in item.value for item in app.warning))

    def test_valid_typical_property_predicts_and_adds_session_history(self) -> None:
        app = self.submit(self.open_prediction_page())

        self.assertEqual(len(app.error), 0)
        self.assertEqual(len(app.success), 1)
        self.assertIn("$", app.success[0].value)
        self.assertEqual(len(app.dataframe), 1)

    def test_valid_absent_structures_and_unseen_category_are_supported(self) -> None:
        app = self.open_prediction_page()
        app.number_input(key="basement_area").set_value(0)
        app.selectbox(key="basement_quality").set_value("None")
        app.number_input(key="garage_capacity").set_value(0)
        app.number_input(key="garage_area").set_value(0)
        app.selectbox(key="garage_type").set_value("None")
        app.selectbox(key="neighborhood").set_value("Other / not listed")
        app = self.submit(app)

        self.assertEqual(len(app.error), 0)
        self.assertEqual(len(app.success), 1)

    def test_invalid_year_order_is_rejected_with_helpful_message(self) -> None:
        app = self.open_prediction_page()
        app.number_input(key="year_built").set_value(2020)
        app.number_input(key="year_remodeled").set_value(2020)
        app.number_input(key="year_sold").set_value(2010)
        app = self.submit(app)

        self.assertTrue(any("Year built" in item.value for item in app.error))
        self.assertEqual(len(app.success), 0)

    def test_inconsistent_garage_and_basement_inputs_are_rejected(self) -> None:
        garage_app = self.open_prediction_page()
        garage_app.number_input(key="garage_capacity").set_value(0)
        garage_app = self.submit(garage_app)
        self.assertTrue(any("garage type" in item.value.lower() for item in garage_app.error))

        basement_app = self.open_prediction_page()
        basement_app.number_input(key="basement_area").set_value(0)
        basement_app = self.submit(basement_app)
        self.assertTrue(
            any("basement quality" in item.value.lower() for item in basement_app.error)
        )


if __name__ == "__main__":
    unittest.main()
