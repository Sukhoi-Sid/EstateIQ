"""Focused tests using small fixtures, not a substitute project dataset."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from house_price_prediction.feature_engineering import AmesFeatureEngineer  # noqa: E402
from house_price_prediction.preprocessing import (  # noqa: E402
    SkewedLogTransformer,
    build_preprocessor,
    build_regression_pipeline,
    split_target,
)


def _ames_predictors() -> pd.DataFrame:
    """Return minimal rows covering required Ames feature-engineering inputs."""
    return pd.DataFrame(
        {
            "Id": [1, 2, 3, 4],
            "MSSubClass": [20, 60, 30, 120],
            "LotFrontage": [60.0, np.nan, 80.0, 70.0],
            "LotArea": [5000, 7000, 9000, 60000],
            "OverallQual": [5, 7, 6, 8],
            "OverallCond": [5, 5, 6, 5],
            "YearBuilt": [1990, 2000, 1950, 2010],
            "YearRemodAdd": [2000, 2000, 1980, 2010],
            "YrSold": [2008, 2009, 2010, 2011],
            "RoofStyle": ["Gable", np.nan, "Hip", "Gable"],
            "Neighborhood": ["CollgCr", "OldTown", "NAmes", "Edwards"],
            "MasVnrType": ["Stone", np.nan, "None", "BrickFace"],
            "MasVnrArea": [100.0, np.nan, 0.0, 50.0],
            "BsmtQual": ["TA", "NA", np.nan, "Gd"],
            "BsmtCond": ["TA", "NA", np.nan, "TA"],
            "BsmtExposure": ["No", "NA", np.nan, "Gd"],
            "BsmtFinType1": ["Unf", "NA", np.nan, "GLQ"],
            "BsmtFinType2": ["Unf", "NA", np.nan, "Unf"],
            "BsmtFinSF1": [100.0, np.nan, np.nan, 200.0],
            "BsmtFinSF2": [0.0, np.nan, np.nan, 0.0],
            "BsmtUnfSF": [300.0, np.nan, np.nan, 400.0],
            "TotalBsmtSF": [400.0, np.nan, np.nan, 600.0],
            "BsmtFullBath": [1.0, np.nan, np.nan, 1.0],
            "BsmtHalfBath": [0.0, np.nan, np.nan, 0.0],
            "GrLivArea": [1000, 1200, 900, 1800],
            "FullBath": [1, 2, 1, 2],
            "HalfBath": [0, 1, 0, 1],
            "OpenPorchSF": [10, 20, 0, 50],
            "EnclosedPorch": [0, 0, 10, 0],
            "3SsnPorch": [0, 0, 0, 0],
            "ScreenPorch": [0, 0, 0, 10],
            "GarageType": ["Attchd", "NA", np.nan, "Detchd"],
            "GarageFinish": ["Unf", "NA", np.nan, "Fin"],
            "GarageQual": ["TA", "NA", np.nan, "TA"],
            "GarageCond": ["TA", "NA", np.nan, "TA"],
            "GarageYrBlt": [1990.0, np.nan, np.nan, 2010.0],
            "GarageCars": [1.0, np.nan, np.nan, 2.0],
            "GarageArea": [200.0, np.nan, np.nan, 400.0],
            "PoolQC": [np.nan, np.nan, np.nan, np.nan],
            "PoolArea": [np.nan, np.nan, np.nan, np.nan],
        }
    )


class AmesFeatureEngineeringTests(unittest.TestCase):
    def test_builds_aggregates_and_distinguishes_absence_from_unknown(self) -> None:
        predictors = _ames_predictors()
        transformed = AmesFeatureEngineer().fit_transform(predictors)

        self.assertEqual(transformed.loc[0, "TotalSF"], 1400)
        self.assertEqual(transformed.loc[0, "TotalBathrooms"], 2.0)
        self.assertEqual(transformed.loc[0, "TotalPorchSF"], 10)
        self.assertEqual(transformed.loc[0, "HouseAge"], 18)
        self.assertEqual(transformed.loc[0, "RemodeledAge"], 8)
        self.assertEqual(transformed.loc[1, "BsmtQual"], "None")
        self.assertEqual(transformed.loc[1, "BsmtFinSF1"], 0)
        self.assertEqual(transformed.loc[1, "GarageType"], "None")
        self.assertTrue(pd.isna(transformed.loc[1, "RoofStyle"]))
        self.assertEqual(len(transformed), len(predictors))
        self.assertNotIn("SalePrice", transformed.columns)
        self.assertNotIn("Id", transformed.columns)

    def test_target_is_separated_and_rejected_as_a_predictor(self) -> None:
        frame = _ames_predictors().assign(SalePrice=[100000, 120000, 150000, 200000])
        predictors, target = split_target(frame)

        self.assertNotIn("SalePrice", predictors.columns)
        self.assertEqual(target.name, "SalePrice")
        with self.assertRaisesRegex(ValueError, "Remove 'SalePrice'"):
            AmesFeatureEngineer().fit(frame)

    def test_skew_selection_is_fitted_and_log1p_is_applied_safely(self) -> None:
        train = pd.DataFrame({"skewed": [1.0, 2.0, 3.0, 100.0], "rating": [1, 2, 3, 4]})
        transformer = SkewedLogTransformer(skew_threshold=1.0).fit(train)

        self.assertIn("skewed", transformer.skewed_columns_)
        self.assertNotIn("rating", transformer.skewed_columns_)
        actual = transformer.transform(pd.DataFrame({"skewed": [3.0], "rating": [5]}))
        self.assertAlmostEqual(actual.loc[0, "skewed"], np.log1p(3.0))
        with self.assertRaisesRegex(ValueError, "negative values"):
            transformer.transform(pd.DataFrame({"skewed": [-1.0], "rating": [5]}))

    def test_preprocessor_uses_training_statistics_and_ignores_new_categories(self) -> None:
        predictors = _ames_predictors()
        training = predictors.iloc[:3].copy()
        validation = predictors.iloc[3:].copy()
        validation.loc[:, "LotFrontage"] = 10000.0
        preprocessor = build_preprocessor().fit(training)

        columns = preprocessor.named_steps["columns"]
        numeric_columns = columns.transformers_[0][2]
        frontage_index = numeric_columns.index("LotFrontage")
        numeric_imputer = columns.named_transformers_["numeric"].named_steps["imputer"]
        self.assertEqual(numeric_imputer.statistics_[frontage_index], 70.0)

        validation.loc[:, "Neighborhood"] = "UnseenNeighborhood"
        transformed = preprocessor.transform(validation)
        self.assertEqual(transformed.shape[0], len(validation))
        self.assertGreater(transformed.shape[1], 0)
        dense_transformed = (
            transformed.toarray()
            if hasattr(transformed, "toarray")
            else np.asarray(transformed)
        )
        self.assertTrue(np.isfinite(dense_transformed).all())
        feature_names = preprocessor.get_feature_names_out()
        self.assertTrue(
            any(name.endswith("RoofStyle_Missing") for name in feature_names)
        )

    def test_log_target_pipeline_predicts_in_original_price_units(self) -> None:
        predictors = _ames_predictors()
        prices = pd.Series([100000.0, 120000.0, 150000.0, 200000.0], name="SalePrice")
        model = build_regression_pipeline(DummyRegressor(strategy="mean"))
        model.fit(predictors.iloc[:3], prices.iloc[:3])

        new_house = predictors.iloc[[3]].copy()
        new_house.loc[:, "Neighborhood"] = "UnseenNeighborhood"
        prediction = model.predict(new_house)
        expected = np.expm1(np.log1p(prices.iloc[:3]).mean())

        self.assertEqual(prediction.shape, (1,))
        self.assertGreater(prediction[0], 0)
        self.assertAlmostEqual(prediction[0], expected, places=6)


if __name__ == "__main__":
    unittest.main()
