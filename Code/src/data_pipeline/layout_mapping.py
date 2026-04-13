from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


LAYOUT_SHEETS = {
    "origination": "Origination Data File",
    "servicing": "Monthly Performance Data File",
}


def normalize_column_name(name: str) -> str:
    normalized = name.strip().lower()
    normalized = normalized.replace("%", "pct")
    normalized = normalized.replace("&", "and")
    normalized = normalized.replace("/", " ")
    normalized = re.sub(r"[\(\)\-\.]", " ", normalized)
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized


def load_layout_columns(layout_path: Path) -> dict[str, list[str]]:
    columns: dict[str, list[str]] = {}

    for dataset_name, sheet_name in LAYOUT_SHEETS.items():
        layout_df = pd.read_excel(layout_path, sheet_name=sheet_name, header=1)
        layout_df = layout_df[["FIELD POSITION", "ATTRIBUTE NAME"]].dropna()
        layout_df["FIELD POSITION"] = layout_df["FIELD POSITION"].astype(int)
        layout_df = layout_df.sort_values("FIELD POSITION")

        mapped_columns: list[str] = []
        for attribute_name in layout_df["ATTRIBUTE NAME"]:
            column_name = normalize_column_name(str(attribute_name))
            if column_name != "loan_sequence_number":
                prefix = "orig" if dataset_name == "origination" else "svcg"
                column_name = f"{prefix}_{column_name}"
            mapped_columns.append(column_name)

        columns[dataset_name] = mapped_columns

    return columns

