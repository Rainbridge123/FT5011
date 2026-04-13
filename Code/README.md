# FT5011 Project Code Structure

This `Code/` folder now follows the notebook-based workflow we built for your project:

1. ingest raw sample files
2. run reusable EDA
3. clean the monthly panel
4. construct the 24+12 target
5. build reusable manual features
6. create one shared loan-level model split
7. train a first baseline model
8. train a neural baseline on manual features
9. train raw-sequence models
10. test transformer static-fusion variants
11. test sequence-model imbalance strategies
12. test transformer imbalance strategies

## Current Structure

```text
Code/
├── data/                              # raw sample folders and file_layout.xlsx
├── output/
│   ├── figures/
│   ├── models/
│   ├── reports/
│   └── tables/
├── scripts/
│   ├── 0-build_unified_sample_csv.py
│   ├── 1-eda_unified_dataset.ipynb
│   ├── 2-cleaning_pipeline.ipynb
│   ├── 3-target_construction.ipynb
│   ├── 4-manual_feature_engineering.ipynb
│   ├── 4b-create_model_splits.ipynb
│   ├── 5-baseline_model.ipynb
│   ├── 6-deep_learning_manual_features.ipynb
│   ├── 7-sequence_models.ipynb
│   ├── 8-transformer_static_fusion_experiments.ipynb
│   ├── 9-imbalance_strategy_experiments.ipynb
│   └── 10-transformer_imbalance_experiments.ipynb
└── src/
    ├── data_pipeline/
    │   ├── __init__.py
    │   ├── layout_mapping.py
    │   └── sample_ingestion.py
    └── loan_baseline/
        ├── __init__.py
        ├── config.py
        └── manual_feature_engineering.py
```

## What Each Part Does

- `scripts/0-build_unified_sample_csv.py`
  reads all sample folders, applies the `file_layout.xlsx` mapping, and exports one unified CSV.
- `scripts/1-eda_unified_dataset.ipynb`
  performs reusable EDA for any unified dataset.
- `scripts/2-cleaning_pipeline.ipynb`
  cleans the monthly panel and prepares the cleaned dataset.
- `scripts/3-target_construction.ipynb`
  constructs the loan-level target using:
  first 24 months as the feature window, next 12 months as the label window.
- `scripts/4-manual_feature_engineering.ipynb`
  builds manual engineered features and saves reusable feature artifacts under
  `output/tables/manual_features/`.
- `scripts/4b-create_model_splits.ipynb`
  creates the shared loan-level train/validation/test split used by all model notebooks.
- `scripts/5-baseline_model.ipynb`
  loads the saved manual-feature artifact and shared split, applies feature selection, and trains the first baseline models.
- `scripts/6-deep_learning_manual_features.ipynb`
  trains a PyTorch MLP on the same manual-feature artifact and shared split as a neural tabular baseline.
- `scripts/7-sequence_models.ipynb`
  builds raw 24-month sequence tensors using the shared split and trains GRU and transformer late-fusion sequence models.
- `scripts/8-transformer_static_fusion_experiments.ipynb`
  quickly tests transformer static-token and static-add fusion variants using the saved sequence artifact.
- `scripts/9-imbalance_strategy_experiments.ipynb`
  compares `pos_weight`, `WeightedRandomSampler`, and focal loss for the GRU late-fusion sequence model.
- `scripts/10-transformer_imbalance_experiments.ipynb`
  compares weighted BCE and focal loss for transformer static-token and static-add models.
- `src/data_pipeline/`
  contains reusable ingestion logic for raw sample files.
- `src/loan_baseline/manual_feature_engineering.py`
  contains reusable logic for:
  windowing, label construction, and baseline feature engineering.

## Quick Start

Build a unified sample CSV:

```bash
cd /Users/rainbridge/Desktop/FT5011/Project/Code
python scripts/0-build_unified_sample_csv.py --overwrite
```

If you want to test only some years:

```bash
cd /Users/rainbridge/Desktop/FT5011/Project/Code
python scripts/0-build_unified_sample_csv.py --years 2011 2012 --overwrite
```

If the sample is still too large, filter at ingestion time:

```bash
cd /Users/rainbridge/Desktop/FT5011/Project/Code
python scripts/0-build_unified_sample_csv.py --min-loan-age 24 --overwrite
```

## Recommended Workflow

Run the project in this order:

1. `0-build_unified_sample_csv.py`
2. `1-eda_unified_dataset.ipynb`
3. `2-cleaning_pipeline.ipynb`
4. `3-target_construction.ipynb`
5. `4-manual_feature_engineering.ipynb`
6. `4b-create_model_splits.ipynb`
7. `5-baseline_model.ipynb`
8. `6-deep_learning_manual_features.ipynb`
9. `7-sequence_models.ipynb`
10. `8-transformer_static_fusion_experiments.ipynb`
11. `9-imbalance_strategy_experiments.ipynb`
12. `10-transformer_imbalance_experiments.ipynb`

## Notes

- The current modeling task is loan-level delinquency prediction.
- Feature window:
  months 1 to 24.
- Label window:
  months 25 to 36.
- The manual-feature notebook writes the shared modeling table that can be reused by both baseline and deep learning experiments.
- The split notebook writes `output/tables/model_splits/loan_split_2011.csv`; all model notebooks should use this file instead of creating their own random split.
- The baseline notebook currently supports `RandomForest` out of the box.
- `LightGBM` and `XGBoost` are scaffolded in the notebook, but need those packages installed before they can run.
- The deep learning manual-feature notebook is designed for the `DeepLearning` conda environment and uses PyTorch.
- The sequence-model notebook is also designed for the `DeepLearning` conda environment and starts with GRU and transformer late-fusion models.
- The transformer static-fusion notebook reuses the sequence artifact saved by `7-sequence_models.ipynb`.
- The imbalance-strategy notebook also reuses the sequence artifact saved by `7-sequence_models.ipynb`.
- The transformer imbalance notebook tests focal loss on transformer static-fusion models using the same sequence artifact.
