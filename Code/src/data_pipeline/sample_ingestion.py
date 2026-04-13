from __future__ import annotations

from pathlib import Path

import pandas as pd

from loan_baseline.config import DATA_DIR, TABLE_DIR
from data_pipeline.layout_mapping import load_layout_columns


def discover_sample_years(sample_root: Path | None = None) -> list[int]:
    root = sample_root or (DATA_DIR / "sample")
    years: list[int] = []

    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        if not path.name.startswith("sample_"):
            continue
        try:
            years.append(int(path.name.split("_")[-1]))
        except ValueError:
            continue

    return years


def get_sample_file_paths(year: int, sample_root: Path | None = None) -> tuple[Path, Path]:
    root = sample_root or (DATA_DIR / "sample")
    year_dir = root / f"sample_{year}"
    orig_path = year_dir / f"sample_orig_{year}.txt"
    svcg_path = year_dir / f"sample_svcg_{year}.txt"

    if not orig_path.exists() or not svcg_path.exists():
        raise FileNotFoundError(f"Could not find both sample files for {year} in {year_dir}.")

    return orig_path, svcg_path


def _find_eligible_loan_ids(
    svcg_path: Path,
    svcg_columns: list[str],
    chunk_size: int,
    min_loan_age: int | None,
) -> set[str] | None:
    if min_loan_age is None:
        return None

    eligible_ids: set[str] = set()

    for svcg_chunk in pd.read_csv(
        svcg_path,
        sep="|",
        header=None,
        names=svcg_columns,
        dtype=str,
        keep_default_na=False,
        chunksize=chunk_size,
    ):
        loan_age = pd.to_numeric(svcg_chunk["svcg_loan_age"], errors="coerce")
        matched_ids = svcg_chunk.loc[loan_age > min_loan_age, "loan_sequence_number"]
        eligible_ids.update(matched_ids.dropna().astype(str))

    return eligible_ids


def _load_filtered_origination(
    orig_path: Path,
    orig_columns: list[str],
    eligible_ids: set[str] | None,
) -> pd.DataFrame:
    orig_df = pd.read_csv(
        orig_path,
        sep="|",
        header=None,
        names=orig_columns,
        dtype=str,
        keep_default_na=False,
    )

    if eligible_ids is not None:
        orig_df = orig_df[orig_df["loan_sequence_number"].isin(eligible_ids)].copy()

    return orig_df


def build_unified_sample_csv(
    output_path: Path | None = None,
    years: list[int] | None = None,
    chunk_size: int = 200_000,
    overwrite: bool = False,
    min_loan_age: int | None = None,
) -> Path:
    layout_path = DATA_DIR / "file_layout.xlsx"
    sample_root = DATA_DIR / "sample"
    output_csv = output_path or (TABLE_DIR / "sample_unified.csv")

    if output_csv.exists() and not overwrite:
        raise FileExistsError(f"{output_csv} already exists. Re-run with overwrite enabled.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if output_csv.exists():
        output_csv.unlink()

    selected_years = years or discover_sample_years(sample_root)
    if not selected_years:
        raise FileNotFoundError(f"No sample years were found under {sample_root}.")

    mapped_columns = load_layout_columns(layout_path)
    orig_columns = mapped_columns["origination"]
    svcg_columns = mapped_columns["servicing"]

    ordered_columns = [
        "sample_year",
        "loan_sequence_number",
        *[col for col in orig_columns if col != "loan_sequence_number"],
        *[col for col in svcg_columns if col != "loan_sequence_number"],
    ]

    write_header = True

    for year in selected_years:
        orig_path, svcg_path = get_sample_file_paths(year, sample_root)
        print(f"Loading sample year {year}")

        eligible_ids = _find_eligible_loan_ids(
            svcg_path=svcg_path,
            svcg_columns=svcg_columns,
            chunk_size=chunk_size,
            min_loan_age=min_loan_age,
        )
        if eligible_ids is not None:
            print(f"  eligible loans with svcg_loan_age > {min_loan_age}: {len(eligible_ids)}")

        orig_df = _load_filtered_origination(
            orig_path=orig_path,
            orig_columns=orig_columns,
            eligible_ids=eligible_ids,
        )
        print(f"  origination rows kept: {len(orig_df)}")

        for chunk_id, svcg_chunk in enumerate(
            pd.read_csv(
                svcg_path,
                sep="|",
                header=None,
                names=svcg_columns,
                dtype=str,
                keep_default_na=False,
                chunksize=chunk_size,
            ),
            start=1,
        ):
            if eligible_ids is not None:
                svcg_chunk = svcg_chunk[svcg_chunk["loan_sequence_number"].isin(eligible_ids)].copy()
                if svcg_chunk.empty:
                    continue

            merged_chunk = svcg_chunk.merge(orig_df, on="loan_sequence_number", how="left", validate="many_to_one")
            merged_chunk.insert(0, "sample_year", year)
            merged_chunk = merged_chunk[ordered_columns]
            merged_chunk.to_csv(output_csv, mode="w" if write_header else "a", header=write_header, index=False)
            write_header = False
            print(f"  wrote chunk {chunk_id} for {year} with {len(merged_chunk)} rows")

    if write_header:
        empty_df = pd.DataFrame(columns=ordered_columns)
        empty_df.to_csv(output_csv, index=False)

    return output_csv

