from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_pipeline.sample_ingestion import build_unified_sample_csv, discover_sample_years


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read all sample files, map columns from file_layout.xlsx, and export one unified CSV."
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="*",
        default=None,
        help="Optional sample years to include. Default: all years found under Code/data/sample.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "output" / "tables" / "sample_unified.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=200_000,
        help="Number of servicing rows to process per chunk.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output CSV if it already exists.",
    )
    parser.add_argument(
        "--min-loan-age",
        type=int,
        default=None,
        help="Keep only loans whose servicing history contains svcg_loan_age greater than this value.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_years = args.years or discover_sample_years()
    output_path = build_unified_sample_csv(
        output_path=args.output,
        years=selected_years,
        chunk_size=args.chunk_size,
        overwrite=args.overwrite,
        min_loan_age=args.min_loan_age,
    )

    print("Finished building unified sample CSV")
    print(f"Years included: {selected_years}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
