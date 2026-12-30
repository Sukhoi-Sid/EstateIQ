"""Download and validate the public Ames housing dataset."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from house_price_prediction.data import download_ames_housing  # noqa: E402


def main() -> None:
    """Download the source dataset and report the observed schema."""
    destination = PROJECT_ROOT / "data" / "raw" / "house_prices.arff"
    frame = download_ames_housing(destination)
    print(f"Dataset saved to: {destination}")
    print(f"Rows: {len(frame):,}")
    print(f"Columns (including target): {len(frame.columns):,}")
    print("Target: SalePrice")


if __name__ == "__main__":
    main()
