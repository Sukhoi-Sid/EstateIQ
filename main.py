"""Run Phase 1 Kaggle dataset validation and inspection."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from house_price_prediction.data_loader import inspect_competition_data  # noqa: E402


def main() -> int:
    """Inspect the official Kaggle train.csv and test.csv files."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    try:
        inspect_competition_data(raw_dir)
    except (FileNotFoundError, ValueError, UnicodeDecodeError) as error:
        print(f"Dataset validation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
