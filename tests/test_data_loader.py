"""Phase 1 tests that do not create or substitute competition data."""

from pathlib import Path
import tempfile
import unittest
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from house_price_prediction.data_loader import load_competition_data  # noqa: E402


class DatasetFileValidationTests(unittest.TestCase):
    def test_missing_competition_files_give_manual_download_instructions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaises(FileNotFoundError) as error:
                load_competition_data(Path(temporary_directory))

        message = str(error.exception)
        self.assertIn("train.csv", message)
        self.assertIn("test.csv", message)
        self.assertIn("kaggle.com/competitions/", message)


if __name__ == "__main__":
    unittest.main()
