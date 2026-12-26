# 🏠 House Price Prediction using XGBoost Regressor

An end-to-end, leakage-free machine learning pipeline that predicts residential sale prices in King County (Seattle, USA) using `kc_house_data.csv`. The project is structured into two independently executable Jupyter notebooks covering Exploratory Data Analysis (EDA) and Feature Engineering, Modeling, Explainability, and Inference.

---

## Project Overview

Manual property valuation in real estate is slow, subjective, and susceptible to bias—overpricing causes listings to stagnate, while underpricing leaves revenue on the table. This project frames valuation as a supervised continuous regression task (`price` in USD) and builds a production-ready **XGBoost Regressor** pipeline wrapped with:

- **Leakage-free preprocessing:** `TargetEncoder` for `zipcode` fit strictly inside scikit-learn pipelines and `GroupShuffleSplit` / `GroupKFold` grouped by property `id` so repeat sales never cross between train and test.
- **Evidence-based target transformation:** `TransformedTargetRegressor` modeling `log1p(price)` and inverting back to USD (`expm1`), motivated by raw price skewness (`4.02` → `0.43`).
- **Multi-angle explainability:** Native XGBoost gain importance, test-set permutation importance, SHAP beeswarm & waterfall plots, and partial dependence plots (PDP).
- **Calibrated uncertainty:** Empirical **80% prediction intervals** (`×0.84` to `×1.18`, achieving **80.4%** test coverage) derived from out-of-fold cross-validation ratios.

### Key Highlights
- **Dataset:** 21,613 sales × 21 columns (21,436 unique property IDs; May 2, 2014 – May 27, 2015)
- **Tuned XGBoost (Unseen Test Set):** **MAE $58,984** | **RMSE $104,481** | **MAPE 11.05%** | **R² 0.922**
- **Temporal Holdout (`>= 2015-03`):** **MAE $69,552** | **RMSE $124,035** | **MAPE 12.15%** | **R² 0.889**

---

## Project Structure

```text
House-Price-Prediction-using-XG-Boost-Regressor/
├── data/
│   ├── raw/
│   │   └── kc_house_data.csv
│   └── processed/
│       ├── train_split.csv
│       └── test_split.csv
├── models/
│   └── house_price_model.pkl
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_feature_engineering_and_modeling.ipynb
│   └── House_Price_Prediction_XGBoost.ipynb
├── references/
│   ├── problem_statement.md
│   ├── project_workflow.png
│   └── reference_notebook_from_themanhattanproject.ipynb
├── reports/
│   ├── artifacts/
│   │   ├── baseline_cv_results.csv
│   │   ├── best_params.json
│   │   ├── error_by_segment.csv
│   │   ├── final_metrics.csv
│   │   └── model_metadata.json
│   └── figures/
│       ├── eda/
│       │   ├── 01_target_distribution.png
│       │   ├── 02_categorical_ordinal_vs_price.png
│       │   ├── 03_zipcode_median_prices.png
│       │   ├── 04_numerical_distributions.png
│       │   ├── 05_correlation_heatmap.png
│       │   ├── 06_size_vs_price_scatter.png
│       │   ├── 07_geospatial_price_map.png
│       │   └── 08_temporal_sales_trend.png
│       └── modeling/
│           ├── 01_baseline_cv_comparison.png
│           ├── 02_residual_diagnostics.png
│           ├── 03_xgb_gain_importance.png
│           ├── 04_permutation_importance.png
│           ├── 05_shap_beeswarm.png
│           ├── 06_shap_waterfall.png
│           └── 07_partial_dependence.png
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Environment Setup & Execution

### 1. Install Dependencies
```powershell
# 1. Create the virtual environment
python -m venv .venv

# 2. Activate it
.\.venv\Scripts\Activate.ps1

# 3. Upgrade packaging tools
python -m pip install --upgrade pip setuptools wheel

# 4. Install project dependencies
python -m pip install -r requirements.txt
```

Core dependencies include `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `plotly`, `scikit-learn`, `xgboost`, `shap`, `joblib`, `jupyter`, `ipykernel`, `nbformat`, `nbconvert`, and `nbclient`.

### 2. Run Notebooks Sequentially
Both notebooks resolve `PROJECT_ROOT` dynamically using `pathlib.Path`, so they run identically from either the project root or inside `notebooks/`.

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploratory_data_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_feature_engineering_and_modeling.ipynb
```

Or open and run them interactively in **Jupyter Lab / VS Code / Google Colab**:
1. `notebooks/01_exploratory_data_analysis.ipynb` — Audits schema, target skewness, feature distributions, correlations, geospatial map, and temporal trends. Saves figures to `reports/figures/eda/`.
2. `notebooks/02_feature_engineering_and_modeling.ipynb` — Engineers features, compares CV baselines, tunes XGBoost, evaluates on unseen test & temporal holdout splits, explains predictions, and saves all processed data, metrics, figures, and `models/house_price_model.pkl`.

### 3. Running in Google Colab (Recommended if Blocked on Windows)
If local execution is blocked by a Windows Application Control policy error (e.g., `ImportError: DLL load failed while importing rpds`), run the notebooks in Google Colab:

1. Zip the project folder (excluding `.venv/`) and upload it to Google Colab.
2. Unzip the project and install dependencies:
   ```python
   !unzip -q House-Price-Prediction-using-XG-Boost-Regressor.zip -d /content/project
   %cd /content/project
   !pip install -q -r requirements.txt
   ```
3. Execute both notebooks sequentially:
   ```python
   !jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploratory_data_analysis.ipynb
   !jupyter nbconvert --to notebook --execute --inplace notebooks/02_feature_engineering_and_modeling.ipynb
   ```
4. Zip and download the executed notebooks and generated artifacts:
   ```python
   !zip -r executed_outputs.zip notebooks/ reports/ data/processed/ models/
   from google.colab import files
   files.download("executed_outputs.zip")
   ```

---

## Feature Engineering

All transformations are encapsulated inside a single `engineer_features()` function using **only input features** (never `price`), bringing the modeling matrix to **28 features**:

| Feature | Category | Rationale |
| :--- | :--- | :--- |
| `sale_year`, `sale_month` | Temporal | Captures market timing and seasonal sales patterns |
| `house_age` | Temporal | Property age at the time of sale (`sale_year - yr_built`) |
| `is_renovated`, `years_since_update` | Temporal | Distinguishes renovated homes and recency of last major update |
| `basement_ratio` | Structural Ratio | Share of living area located in the basement (`sqft_basement / sqft_living`) |
| `living_lot_ratio` | Structural Ratio | Building density relative to total lot size (`sqft_living / sqft_lot`) |
| `living_vs_neighbors` | Neighborhood Ratio | Size relative to the 15 nearest neighbors (`sqft_living / sqft_living15`) |
| `dist_seattle_km`, `dist_bellevue_km` | Geospatial | Approximate distance (km) to Seattle and Bellevue job centers |

Additional cleaning & preprocessing safeguards:
- Corrected the single `bedrooms == 33` typo (in a 1,620 sqft home) to `3`.
- Retained exact `lat` and `long` coordinates to preserve localized pricing clusters.
- Retained repeat sales (`177` duplicate property IDs) while grouping splits by `id` (`GroupShuffleSplit` 80/20: 17,289 train / 4,324 test).
- Applied scikit-learn `TargetEncoder` to `zipcode` **inside** the cross-validated pipeline.

<!--
Reproducibility & Pipeline Safeguards:
- Fixed RANDOM_STATE = 42 across splitting, encoding, model training, RandomizedSearchCV, and permutation importance.
- Zero-leakage design: property IDs are strictly separated via GroupShuffleSplit and 3-fold GroupKFold, while TargetEncoder and StandardScaler (Ridge only) fit solely on training folds.
- Project architecture and pipeline maintained by Rittik Das.
- Raw data (data/raw/kc_house_data.csv), reference materials (references/), and the original combined notebook remain unmodified.
- All notebook paths resolve dynamically relative to PROJECT_ROOT with no hardcoded machine-specific directories.
-->

---

## Summary of Results

### Baseline Model Comparison (3-Fold `GroupKFold` CV on Training Set)

| Model | MAE (USD) | RMSE (USD) | MAPE (%) | R² |
| :--- | ---: | ---: | ---: | ---: |
| **XGBoost (default)** | **$67,051.58** | **$129,525.07** | **12.36%** | **0.874** |
| Random Forest | $69,049.01 | $139,580.74 | 12.50% | 0.854 |
| Ridge Regression | $79,085.53 | $142,278.93 | 14.40% | 0.846 |
| Median guess (Dummy) | $220,952.95 | $375,283.07 | 42.50% | -0.060 |

### Tuned XGBoost Performance (`RandomizedSearchCV` optimizing MAPE)

Best CV MAPE: **11.34%** (improved from **12.36%** default) with:
`n_estimators=900`, `learning_rate=0.02`, `max_depth=7`, `min_child_weight=1`, `subsample=0.8`, `colsample_bytree=0.5`, `gamma=0`, `reg_alpha=0.01`, `reg_lambda=2`.

| Evaluation Split | MAE (USD) | RMSE (USD) | MAPE (%) | R² |
| :--- | ---: | ---: | ---: | ---: |
| Train (17,289 rows) | $37,509 | $59,274 | 7.40% | 0.974 |
| **Test — Unseen Group Split (4,324 rows)** | **$58,984** | **$104,481** | **11.05%** | **0.922** |
| Temporal Holdout `>= 2015-03` (4,654 rows) | $69,552 | $124,035 | 12.15% | 0.889 |

### Error Analysis by Price Segment (Unseen Test Set)

| Price Segment | Houses | MAE (USD) | MAPE (%) | Avg Bias (Pred − Actual) |
| :--- | ---: | ---: | ---: | ---: |
| `< $300k` | 882 | $34,177 | 15.9% | +$18,346 |
| `$300k – $500k` | 1,611 | $36,480 | 9.3% | +$2,315 |
| `$500k – $750k` | 1,085 | $55,925 | 9.2% | -$14,163 |
| `$750k – $1M` | 433 | $92,598 | 10.7% | -$16,026 |
| `$1M – $2M` | 275 | $172,115 | 12.8% | -$82,123 |
| `> $2M` | 38 | $474,407 | 16.0% | -$364,320 |

---

## Key Insights & Interpretation

- **Location, Size, and Build Quality Dominate:** Permutation importance on the unseen test set identifies `zipcode` (**+8.64 pp** MAPE increase), `sqft_living` (**+6.53 pp**), `lat` (**+6.23 pp**), `grade` (**+5.79 pp**), `dist_seattle_km` (**+3.19 pp**), `sqft_living15` (**+1.87 pp**), and `dist_bellevue_km` (**+1.32 pp**) as the strongest price drivers.
- **Engineered Geospatial & Neighborhood Features Paid Off:** Both `dist_seattle_km` and `dist_bellevue_km` rank among the top 7 most impactful features, complementing raw coordinates and target-encoded zipcodes.
- **Well-Calibrated Mid-Market Predictions:** The `$300k–$750k` bulk of the market achieves **9.2%–9.3% MAPE** with minimal bias.
- **Honest Uncertainty Quantification:** Out-of-fold 80% prediction interval multipliers (`×0.84` to `×1.18`) achieved **80.4%** coverage on the unseen test set.
- **Sample Inference Output:** For the 3-bed, 2.5-bath, 2,000 sqft home in zipcode `98103`, the model predicts **$692,120** with a likely 80% range of **$580,979 to $820,081**.

---

## Saved Artifacts & Visualizations

| Category | Artifact Path | Description |
| :--- | :--- | :--- |
| Model Bundle | `models/house_price_model.pkl` | Full `TransformedTargetRegressor` pipeline, feature list, and 80% interval multipliers |
| Processed Data | `data/processed/train_split.csv`, `data/processed/test_split.csv` | Group-split engineered datasets |
| Metrics & Metadata | `reports/artifacts/baseline_cv_results.csv` | 3-fold `GroupKFold` CV benchmark table |
| Metrics & Metadata | `reports/artifacts/best_params.json` | Best `RandomizedSearchCV` hyperparameters and CV MAPE |
| Metrics & Metadata | `reports/artifacts/final_metrics.csv` | Train, test, and temporal holdout metrics |
| Metrics & Metadata | `reports/artifacts/error_by_segment.csv` | Test error and bias breakdown by price tier |
| Metrics & Metadata | `reports/artifacts/model_metadata.json` | Model summary, interval multipliers, coverage, and feature list |
| EDA Figures | `reports/figures/eda/01`–`08_*.png` | Target skew, categorical/ordinal, zipcode, distributions, heatmap, scatter, geo map, temporal trend |
| Modeling Figures | `reports/figures/modeling/01`–`07_*.png` | CV comparison, residuals, gain importance, permutation importance, SHAP beeswarm/waterfall, PDP |

---

## Notes & Limitations

- **Historical & Geographic Scope:** Data covers King County sales from **May 2014 to May 2015** only; predictions are not valid for current market prices or other regions without retraining.
- **Unobserved Factors:** Interior photos/finishes, school district quality, and crime statistics are not present in the dataset.
- **Luxury Tail Underprediction:** Very expensive properties (`> $2M`, only 38 test homes) are rare and unique, resulting in larger dollar errors and systematic underprediction (`-$364,320` avg bias); manual appraisal is recommended for luxury listings.
- **Location Consistency at Inference:** Keep `zipcode`, `lat`, and `long` consistent when calling `predict_house_price()`.
- **Local Environment Note:** On systems where Windows Application Control blocks the `rpds` DLL used by `nbformat`/`nbconvert`, execute the notebooks in Google Colab or an unrestricted Python environment.
