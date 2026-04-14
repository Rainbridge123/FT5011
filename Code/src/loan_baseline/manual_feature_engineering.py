from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STATIC_NUMERIC_COLUMNS = [
    "orig_credit_score",
    "orig_mortgage_insurance_percentage_mi_pct",
    "orig_number_of_units",
    "orig_original_combined_loan_to_value_cltv",
    "orig_original_debt_to_income_dti_ratio",
    "orig_original_upb",
    "orig_original_loan_to_value_ltv",
    "orig_original_interest_rate",
    "orig_original_loan_term",
    "orig_number_of_borrowers",
]

STATIC_CATEGORICAL_COLUMNS = [
    "orig_first_time_homebuyer_flag",
    "orig_occupancy_status",
    "orig_channel",
    "orig_prepayment_penalty_mortgage_ppm_flag",
    "orig_amortization_type_formerly_product_type",
    "orig_property_state",
    "orig_property_type",
    "orig_loan_purpose",
    "orig_seller_name",
    "orig_servicer_name",
    "orig_program_indicator",
    "orig_harp_indicator",
    "orig_property_valuation_method",
    "orig_interest_only_i_o_indicator",
    "orig_mortgage_insurance_cancellation_indicator",
]

SERVICING_NUMERIC_SPECS = {
    "svcg_current_actual_upb": ("current_actual_upb", "decrease"),
    "svcg_current_interest_rate": ("current_interest_rate", None),
    "svcg_loan_age": ("loan_age", "increase"),
    "svcg_remaining_months_to_legal_maturity": ("remaining_months_to_maturity", "decrease"),
    "svcg_current_deferred_upb": ("current_deferred_upb", None),
    "svcg_estimated_loan_to_value_eltv": ("estimated_ltv", None),
    "svcg_interest_bearing_upb": ("interest_bearing_upb", "decrease"),
}

SPECIAL_MISSING_TOKENS = {"", "nan", "none", "null", "na", "n/a"}
EPS = 1e-9


@dataclass(frozen=True)
class WindowConfig:
    feature_window_months: int = 24
    label_window_months: int = 12

    @property
    def min_total_months(self) -> int:
        return self.feature_window_months + self.label_window_months


def clean_string(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip()
    return cleaned.mask(cleaned.str.lower().isin(SPECIAL_MISSING_TOKENS))


def parse_mixed_date(series: pd.Series) -> pd.Series:
    text = clean_string(series)
    yyyy_mm_mask = text.str.fullmatch(r"\d{6}", na=False)

    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if yyyy_mm_mask.any():
        parsed.loc[yyyy_mm_mask] = pd.to_datetime(text.loc[yyyy_mm_mask], format="%Y%m", errors="coerce")
    if (~yyyy_mm_mask).any():
        parsed.loc[~yyyy_mm_mask] = pd.to_datetime(text.loc[~yyyy_mm_mask], errors="coerce")
    return parsed


def _safe_first(values: np.ndarray) -> float:
    valid = values[~np.isnan(values)]
    return float(valid[0]) if valid.size else np.nan


def _safe_last(values: np.ndarray) -> float:
    valid = values[~np.isnan(values)]
    return float(valid[-1]) if valid.size else np.nan


def _nan_slope(values: np.ndarray) -> float:
    mask = ~np.isnan(values)
    if mask.sum() < 2:
        return np.nan
    x = np.arange(len(values), dtype=float)[mask]
    y = values[mask].astype(float)
    x_centered = x - x.mean()
    denom = np.sum(x_centered**2)
    if denom <= 0:
        return np.nan
    return float(np.sum(x_centered * (y - y.mean())) / denom)


def _nonmonotonic_ratio(values: np.ndarray, direction: str | None) -> float:
    valid = values[~np.isnan(values)]
    if direction is None or valid.size < 2:
        return np.nan
    diffs = np.diff(valid)
    if direction == "decrease":
        return float((diffs > 0).mean())
    if direction == "increase":
        return float((diffs < 0).mean())
    return np.nan


def _max_consecutive_positive(values: np.ndarray) -> int:
    best = 0
    current = 0
    for value in values:
        if value > 0:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return int(best)


def _nanmean_or_nan(values: np.ndarray) -> float:
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return np.nan
    return float(valid.mean())


def _summarize_numeric_sequence(values: np.ndarray, prefix: str, direction: str | None = None) -> dict[str, float]:
    valid = values[~np.isnan(values)]
    summary: dict[str, float] = {
        f"{prefix}_missing_count": float(np.isnan(values).sum()),
        f"{prefix}_missing_share": float(np.isnan(values).mean()),
        f"{prefix}_first": np.nan,
        f"{prefix}_last": np.nan,
        f"{prefix}_mean": np.nan,
        f"{prefix}_std": np.nan,
        f"{prefix}_min": np.nan,
        f"{prefix}_max": np.nan,
        f"{prefix}_delta": np.nan,
        f"{prefix}_delta_pct": np.nan,
        f"{prefix}_slope": np.nan,
        f"{prefix}_early_mean": np.nan,
        f"{prefix}_late_mean": np.nan,
        f"{prefix}_late_minus_early": np.nan,
        f"{prefix}_nonmonotonic_ratio": _nonmonotonic_ratio(values, direction),
        f"{prefix}_volatility": np.nan,
    }

    if valid.size == 0:
        return summary

    first = _safe_first(values)
    last = _safe_last(values)
    mean = _nanmean_or_nan(values)
    std = float(np.nanstd(values))
    early_mean = _nanmean_or_nan(values[:6]) if len(values) >= 6 else mean
    late_mean = _nanmean_or_nan(values[-6:]) if len(values) >= 6 else mean

    summary.update(
        {
            f"{prefix}_first": first,
            f"{prefix}_last": last,
            f"{prefix}_mean": mean,
            f"{prefix}_std": std,
            f"{prefix}_min": float(np.nanmin(values)),
            f"{prefix}_max": float(np.nanmax(values)),
            f"{prefix}_delta": last - first,
            f"{prefix}_delta_pct": (last - first) / (abs(first) + EPS),
            f"{prefix}_slope": _nan_slope(values),
            f"{prefix}_early_mean": early_mean,
            f"{prefix}_late_mean": late_mean,
            f"{prefix}_late_minus_early": late_mean - early_mean,
            f"{prefix}_volatility": std / (abs(mean) + EPS),
        }
    )
    return summary


def _summarize_delinquency(values: np.ndarray, raw_values: pd.Series) -> dict[str, float]:
    positive_mask = values > 0
    delinquent_positions = np.where(positive_mask)[0]
    summary: dict[str, float] = {
        "feature_max_delinquency_24m": float(np.nanmax(values)) if np.isfinite(values).any() else np.nan,
        "feature_mean_delinquency_24m": float(np.nanmean(values)) if np.isfinite(values).any() else np.nan,
        "feature_delinquent_month_count_24m": float(positive_mask.sum()),
        "feature_delinquent_month_share_24m": float(positive_mask.mean()) if len(values) else np.nan,
        "feature_first_delinquent_month_24m": float(delinquent_positions[0] + 1) if delinquent_positions.size else np.nan,
        "feature_last_delinquent_month_24m": float(delinquent_positions[-1] + 1) if delinquent_positions.size else np.nan,
        "feature_max_consecutive_delinquency_24m": float(_max_consecutive_positive(np.nan_to_num(values, nan=0.0))),
        "feature_ever_30plus_24m": float((values > 0).any()),
        "feature_ever_60plus_24m": float((values >= 2).any()),
        "feature_ever_90plus_24m": float((values >= 3).any()),
        "feature_non_numeric_delinquency_count_24m": float(raw_values.notna().sum() - np.isfinite(values).sum()),
        "feature_missing_delinquency_count_24m": float(np.isnan(values).sum()),
    }
    if delinquent_positions.size:
        summary["feature_months_since_last_delinquency_24m"] = float(len(values) - (delinquent_positions[-1] + 1))
    else:
        summary["feature_months_since_last_delinquency_24m"] = float(len(values))
    return summary


def prepare_windowed_panel(
    monthly_df: pd.DataFrame,
    config: WindowConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    if config is None:
        config = WindowConfig()

    required_columns = {
        "loan_sequence_number",
        "svcg_monthly_reporting_period",
        "svcg_current_loan_delinquency_status",
    }
    missing_required = sorted(required_columns - set(monthly_df.columns))
    if missing_required:
        raise KeyError(f"Missing required columns for modeling pipeline: {missing_required}")

    work = monthly_df.copy()
    work["loan_sequence_number"] = clean_string(work["loan_sequence_number"])
    work = work[work["loan_sequence_number"].notna()].copy()

    work["reporting_month"] = parse_mixed_date(work["svcg_monthly_reporting_period"])
    work["delinquency_status_raw"] = clean_string(work["svcg_current_loan_delinquency_status"])
    work["delinquency_status_num"] = pd.to_numeric(work["delinquency_status_raw"], errors="coerce")
    work["delinquency_status_non_numeric"] = work["delinquency_status_raw"].notna() & work["delinquency_status_num"].isna()

    delinquency_value_summary = (
        work["delinquency_status_raw"]
        .value_counts(dropna=False)
        .rename_axis("delinquency_status_raw")
        .reset_index(name="row_count")
    )
    if len(work):
        delinquency_value_summary["row_share"] = delinquency_value_summary["row_count"] / len(work)

    duplicate_mask = work.duplicated(subset=["loan_sequence_number", "reporting_month"], keep=False)
    duplicate_rows = work.loc[duplicate_mask, ["loan_sequence_number", "reporting_month"]].copy()

    work = work.sort_values(["loan_sequence_number", "reporting_month"]).drop_duplicates(
        subset=["loan_sequence_number", "reporting_month"],
        keep="last",
    )

    loan_summary = (
        work.groupby("loan_sequence_number", as_index=False)
        .agg(
            sample_year=("sample_year", "first"),
            total_monthly_records=("reporting_month", "count"),
            missing_reporting_months=("reporting_month", lambda s: int(s.isna().sum())),
            first_reporting_month=("reporting_month", "min"),
            last_reporting_month=("reporting_month", "max"),
        )
    )

    loan_summary["eligible_for_modeling"] = (
        (loan_summary["missing_reporting_months"] == 0)
        & (loan_summary["total_monthly_records"] >= config.min_total_months)
    )

    eligible_loan_ids = set(loan_summary.loc[loan_summary["eligible_for_modeling"], "loan_sequence_number"])
    windowed = work[work["loan_sequence_number"].isin(eligible_loan_ids)].copy()
    windowed = windowed.sort_values(["loan_sequence_number", "reporting_month"]).copy()
    windowed["month_index"] = windowed.groupby("loan_sequence_number").cumcount() + 1

    windowed["window_type"] = np.select(
        [
            windowed["month_index"].between(1, config.feature_window_months),
            windowed["month_index"].between(config.feature_window_months + 1, config.min_total_months),
        ],
        [
            "feature_window",
            "label_window",
        ],
        default="outside_required_window",
    )

    diagnostics = {
        "overview": pd.DataFrame(
            [
                {
                    "rows_raw": len(monthly_df),
                    "rows_after_drop_missing_loan_id": len(work),
                    "raw_unique_loans": monthly_df["loan_sequence_number"].nunique(dropna=True),
                    "eligible_loans": int(loan_summary["eligible_for_modeling"].sum()),
                    "min_total_months_required": config.min_total_months,
                    "duplicate_loan_month_rows": len(duplicate_rows),
                }
            ]
        ),
        "loan_summary": loan_summary,
        "delinquency_value_summary": delinquency_value_summary,
        "duplicate_rows": duplicate_rows,
    }
    return windowed, diagnostics


def build_target_table(
    windowed_df: pd.DataFrame,
    config: WindowConfig | None = None,
) -> pd.DataFrame:
    if config is None:
        config = WindowConfig()

    feature_window = windowed_df[windowed_df["window_type"] == "feature_window"].copy()
    label_window = windowed_df[windowed_df["window_type"] == "label_window"].copy()

    feature_bounds = (
        feature_window.groupby("loan_sequence_number", as_index=False)
        .agg(
            sample_year=("sample_year", "first"),
            input_window_start_month=("reporting_month", "min"),
            input_window_end_month=("reporting_month", "max"),
            feature_window_record_count=("month_index", "count"),
        )
    )

    target_table = (
        label_window.groupby("loan_sequence_number", as_index=False)
        .agg(
            label_window_start_month=("reporting_month", "min"),
            label_window_end_month=("reporting_month", "max"),
            label_window_record_count=("month_index", "count"),
            label_window_max_delinquency=("delinquency_status_num", lambda s: float(s.fillna(0).max())),
            label_window_non_numeric_status_count=("delinquency_status_non_numeric", "sum"),
            label_window_missing_numeric_status_count=("delinquency_status_num", lambda s: int(s.isna().sum())),
        )
    )

    total_months = (
        windowed_df.groupby("loan_sequence_number", as_index=False)
        .agg(total_monthly_records=("month_index", "max"))
    )

    target_table = (
        feature_bounds.merge(target_table, on="loan_sequence_number", how="inner")
        .merge(total_months, on="loan_sequence_number", how="left")
    )

    target_table = target_table[
        (target_table["feature_window_record_count"] == config.feature_window_months)
        & (target_table["label_window_record_count"] == config.label_window_months)
    ].copy()

    target_table["y"] = (target_table["label_window_max_delinquency"] > 0).astype(int)
    target_table["y_60plus"] = (target_table["label_window_max_delinquency"] >= 2).astype(int)
    target_table["y_90plus"] = (target_table["label_window_max_delinquency"] >= 3).astype(int)
    return target_table


def build_manual_feature_table(
    windowed_df: pd.DataFrame,
    config: WindowConfig | None = None,
) -> pd.DataFrame:
    if config is None:
        config = WindowConfig()

    feature_window = windowed_df[windowed_df["window_type"] == "feature_window"].copy()

    available_static_numeric = [col for col in STATIC_NUMERIC_COLUMNS if col in feature_window.columns]
    available_static_categorical = [col for col in STATIC_CATEGORICAL_COLUMNS if col in feature_window.columns]
    available_servicing = {col: spec for col, spec in SERVICING_NUMERIC_SPECS.items() if col in feature_window.columns}

    records: list[dict[str, object]] = []
    for loan_id, loan_df in feature_window.groupby("loan_sequence_number", sort=False):
        loan_df = loan_df.sort_values("month_index")
        first_row = loan_df.iloc[0]

        record: dict[str, object] = {
            "loan_sequence_number": loan_id,
            "sample_year": first_row.get("sample_year"),
            "feature_window_start_month": loan_df["reporting_month"].min(),
            "feature_window_end_month": loan_df["reporting_month"].max(),
            "feature_window_record_count": int(len(loan_df)),
        }

        for col in available_static_numeric:
            record[col] = pd.to_numeric(first_row.get(col), errors="coerce")
        for col in available_static_categorical:
            record[col] = first_row.get(col)

        if {"orig_original_debt_to_income_dti_ratio", "orig_original_loan_to_value_ltv"} <= set(available_static_numeric):
            record["orig_debt_burden"] = (
                record["orig_original_debt_to_income_dti_ratio"] * record["orig_original_loan_to_value_ltv"]
            )
        if {"orig_original_upb", "orig_number_of_borrowers"} <= set(available_static_numeric):
            borrowers = record["orig_number_of_borrowers"]
            record["orig_upb_per_borrower"] = (
                record["orig_original_upb"] / borrowers
                if pd.notna(borrowers) and borrowers != 0
                else np.nan
            )
        if {"orig_credit_score", "orig_original_loan_to_value_ltv"} <= set(available_static_numeric):
            score = record["orig_credit_score"]
            record["orig_ltv_per_credit_score"] = record["orig_original_loan_to_value_ltv"] / (score + EPS) if pd.notna(score) else np.nan
        if {"orig_credit_score", "orig_original_debt_to_income_dti_ratio"} <= set(available_static_numeric):
            score = record["orig_credit_score"]
            record["orig_dti_per_credit_score"] = record["orig_original_debt_to_income_dti_ratio"] / (score + EPS) if pd.notna(score) else np.nan
        if {"orig_original_interest_rate", "orig_original_loan_to_value_ltv"} <= set(available_static_numeric):
            record["orig_rate_x_ltv"] = record["orig_original_interest_rate"] * record["orig_original_loan_to_value_ltv"]

        delinquency_values = pd.to_numeric(loan_df["delinquency_status_num"], errors="coerce").to_numpy(dtype=float)
        record.update(_summarize_delinquency(delinquency_values, loan_df["delinquency_status_raw"]))

        for col, (prefix, direction) in available_servicing.items():
            numeric_values = pd.to_numeric(loan_df[col], errors="coerce").to_numpy(dtype=float)
            record.update(_summarize_numeric_sequence(numeric_values, prefix=prefix, direction=direction))

        upb_first = record.get("current_actual_upb_first")
        upb_last = record.get("current_actual_upb_last")
        orig_upb = record.get("orig_original_upb")
        if pd.notna(upb_first) and pd.notna(upb_last):
            record["upb_reduction_24m"] = upb_first - upb_last
            record["upb_reduction_ratio_24m"] = (upb_first - upb_last) / (abs(upb_first) + EPS)
        if pd.notna(upb_first) and pd.notna(orig_upb):
            record["upb_first_to_orig_ratio"] = upb_first / (orig_upb + EPS)
        if pd.notna(upb_last) and pd.notna(orig_upb):
            record["upb_last_to_orig_ratio"] = upb_last / (orig_upb + EPS)

        loan_age_last = record.get("loan_age_last")
        loan_term = record.get("orig_original_loan_term")
        if pd.notna(loan_age_last) and pd.notna(loan_term):
            record["loan_age_to_term_ratio"] = loan_age_last / (loan_term + EPS)
        remaining_last = record.get("remaining_months_to_maturity_last")
        if pd.notna(remaining_last) and pd.notna(loan_term):
            record["remaining_term_ratio"] = remaining_last / (loan_term + EPS)

        rate_last = record.get("current_interest_rate_last")
        orig_rate = record.get("orig_original_interest_rate")
        if pd.notna(rate_last) and pd.notna(orig_rate):
            record["current_minus_orig_rate"] = rate_last - orig_rate

        eltv_last = record.get("estimated_ltv_last")
        orig_ltv = record.get("orig_original_loan_to_value_ltv")
        if pd.notna(eltv_last) and pd.notna(orig_ltv):
            record["estimated_minus_orig_ltv"] = eltv_last - orig_ltv

        interest_bearing_last = record.get("interest_bearing_upb_last")
        if pd.notna(interest_bearing_last) and pd.notna(upb_last):
            record["interest_bearing_share_last"] = interest_bearing_last / (upb_last + EPS)

        deferred_last = record.get("current_deferred_upb_last")
        if pd.notna(deferred_last) and pd.notna(upb_last):
            record["deferred_share_last"] = deferred_last / (upb_last + EPS)

        if "svcg_zero_balance_code" in loan_df.columns:
            zero_balance_seen = clean_string(loan_df["svcg_zero_balance_code"]).notna().any()
            record["feature_zero_balance_seen_24m"] = float(zero_balance_seen)

        records.append(record)

    feature_table = pd.DataFrame.from_records(records)
    return feature_table


def prepare_feature_window_from_target(
    monthly_df: pd.DataFrame,
    target_df: pd.DataFrame,
    config: WindowConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    if config is None:
        config = WindowConfig()

    monthly_required = {
        "loan_sequence_number",
        "svcg_monthly_reporting_period",
        "svcg_current_loan_delinquency_status",
    }
    missing_monthly = sorted(monthly_required - set(monthly_df.columns))
    if missing_monthly:
        raise KeyError(f"Missing required columns for manual feature construction: {missing_monthly}")

    target_required = {
        "loan_sequence_number",
        "sample_year",
        "input_window_start_month",
        "input_window_end_month",
        "feature_window_record_count",
        "y",
        "y_60plus",
        "y_90plus",
    }
    missing_target = sorted(target_required - set(target_df.columns))
    if missing_target:
        raise KeyError(f"Missing required columns in target dataset: {missing_target}")

    work = monthly_df.copy()
    work["loan_sequence_number"] = clean_string(work["loan_sequence_number"])
    work = work[work["loan_sequence_number"].notna()].copy()

    work["reporting_month"] = parse_mixed_date(work["svcg_monthly_reporting_period"])
    work["delinquency_status_raw"] = clean_string(work["svcg_current_loan_delinquency_status"])
    work["delinquency_status_num"] = pd.to_numeric(work["delinquency_status_raw"], errors="coerce")
    work["delinquency_status_non_numeric"] = work["delinquency_status_raw"].notna() & work["delinquency_status_num"].isna()
    if "sample_year" in work.columns:
        work["sample_year"] = pd.to_numeric(work["sample_year"], errors="coerce").astype("Int64")

    duplicate_mask = work.duplicated(subset=["loan_sequence_number", "reporting_month"], keep=False)
    duplicate_rows = work.loc[duplicate_mask, ["loan_sequence_number", "reporting_month"]].copy()

    work = work.sort_values(["loan_sequence_number", "reporting_month"]).drop_duplicates(
        subset=["loan_sequence_number", "reporting_month"],
        keep="last",
    )

    target = target_df.copy()
    target["loan_sequence_number"] = clean_string(target["loan_sequence_number"])
    target = target[target["loan_sequence_number"].notna()].copy()
    target["sample_year"] = pd.to_numeric(target["sample_year"], errors="coerce").astype("Int64")
    target["input_window_start_month"] = parse_mixed_date(target["input_window_start_month"])
    target["input_window_end_month"] = parse_mixed_date(target["input_window_end_month"])
    target["feature_window_record_count"] = pd.to_numeric(target["feature_window_record_count"], errors="coerce").astype("Int64")

    target = target.drop_duplicates(subset=["loan_sequence_number", "sample_year"], keep="last").copy()

    merge_keys = ["loan_sequence_number"]
    if "sample_year" in work.columns:
        merge_keys.append("sample_year")

    target_window_cols = merge_keys + [
        "input_window_start_month",
        "input_window_end_month",
        "feature_window_record_count",
    ]
    windowed = work.merge(target[target_window_cols], on=merge_keys, how="inner")
    windowed = windowed[
        windowed["reporting_month"].between(
            windowed["input_window_start_month"],
            windowed["input_window_end_month"],
            inclusive="both",
        )
    ].copy()

    windowed = windowed.sort_values(["loan_sequence_number", "reporting_month"]).copy()
    windowed["month_index"] = windowed.groupby("loan_sequence_number").cumcount() + 1
    windowed["window_type"] = "feature_window"

    observed_counts = (
        windowed.groupby("loan_sequence_number", as_index=False)
        .agg(observed_feature_window_records=("month_index", "count"))
    )
    target_counts = target[["loan_sequence_number", "feature_window_record_count"]].copy()
    count_check = observed_counts.merge(target_counts, on="loan_sequence_number", how="right")
    count_check["has_complete_feature_window"] = (
        count_check["observed_feature_window_records"].fillna(0).astype(int)
        == count_check["feature_window_record_count"].fillna(0).astype(int)
    )

    complete_loan_ids = set(count_check.loc[count_check["has_complete_feature_window"], "loan_sequence_number"])
    windowed = windowed[windowed["loan_sequence_number"].isin(complete_loan_ids)].copy()

    diagnostics = {
        "overview": pd.DataFrame(
            [
                {
                    "rows_raw": len(monthly_df),
                    "rows_after_drop_missing_loan_id": len(work),
                    "raw_unique_loans": monthly_df["loan_sequence_number"].nunique(dropna=True),
                    "eligible_loans": len(target),
                    "min_total_months_required": config.min_total_months,
                    "duplicate_loan_month_rows": len(duplicate_rows),
                    "matched_feature_loans": len(complete_loan_ids),
                }
            ]
        ),
        "target_loan_summary": target,
        "feature_window_count_check": count_check,
        "duplicate_rows": duplicate_rows,
    }
    return windowed, diagnostics


def build_baseline_dataset(
    monthly_df: pd.DataFrame,
    target_df: pd.DataFrame,
    config: WindowConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    if config is None:
        config = WindowConfig()

    windowed_df, diagnostics = prepare_feature_window_from_target(
        monthly_df=monthly_df,
        target_df=target_df,
        config=config,
    )
    feature_table = build_manual_feature_table(windowed_df=windowed_df, config=config)

    target_table = target_df.copy()
    target_table["loan_sequence_number"] = clean_string(target_table["loan_sequence_number"])
    if "sample_year" in target_table.columns:
        target_table["sample_year"] = pd.to_numeric(target_table["sample_year"], errors="coerce").astype("Int64")

    target_merge_table = target_table.drop(columns=["feature_window_record_count"], errors="ignore")
    model_df = feature_table.merge(target_merge_table, on=["loan_sequence_number", "sample_year"], how="inner")
    return model_df, feature_table, target_table, diagnostics
