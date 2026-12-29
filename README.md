# LGD Portfolios — Synthetic Loss Given Default Dataset Suite & Modeling Pipeline

An end-to-end, reproducible credit risk modeling repository covering both **high-fidelity synthetic LGD data generation** (`28,000` defaulted exposures across 3 portfolios linked to a 10-year macroeconomic cycle) and a **modular LGD benchmarking pipeline** spanning parametric, zero-and-one-inflated, gradient-boosted, survival/IPCW censoring, and corporate-specific modeling frameworks.

---

## Project Structure

```text
lgd-portfolios/
├── generate_lgd_data.py                   # Reproducible synthetic LGD dataset generator (seed=42)
├── run_pipeline.py                        # End-to-end LGD modeling & evaluation orchestrator
├── requirements.txt                       # Python dependencies
├── README.md                              # Full methodology, schemas, and benchmark results
├── data/
│   ├── macro_data.csv                     # 120 monthly macro observations (Jan 2016 – Dec 2025)
│   ├── retail_mortgages.csv               # 10,000 defaulted retail mortgages (Portfolio 1)
│   ├── unsecured_loans.csv                # 15,000 defaulted unsecured retail loans (Portfolio 2)
│   └── portfolio_corporate.csv            # 3,000 defaulted corporate facilities (Portfolio 3)
├── src/
│   ├── config.py                          # Paths, seed, leak-free feature specs, cutoff dates
│   ├── data_loader.py                     # Safe CSV loading, macro joins, feature engineering, splits
│   ├── models/
│   │   ├── fractional_logit.py            # Papke-Wooldridge Quasi-Binomial GLM baseline
│   │   ├── hurdle_model.py                # Two-Stage Hurdle: P(cure) + E[LGD | cure=0]
│   │   ├── zoib_model.py                  # Zero-and-One-Inflated Beta (ZOIB) exact MLE
│   │   └── gbdt_models.py                 # LightGBM, XGBoost & Two-Stage GBDT
│   ├── censoring.py                       # Naive vs. Mature-Only vs. Kaplan-Meier IPCW adjustment
│   ├── evaluation.py                      # Account, EAD-weighted, Normal vs. Downturn & cohort metrics
│   └── corporate_extras.py                # Obligor StratifiedGroupKFold & market_lgd calibration
└── outputs/
    ├── metrics_summary.csv                # Full 18-row model comparison table across all 3 portfolios
    ├── downturn_calibration.csv           # Normal vs. Downturn bias & downturn lift capture
    ├── censoring_comparison.csv           # Naive vs. Mature-Only vs. IPCW training comparison
    ├── corporate_group_kfold.csv          # Obligor GroupKFold vs. Naive KFold leakage audit
    ├── corporate_market_calibration.csv   # 30-day market_lgd -> workout_lgd calibration report
    └── plots/
        ├── lgd_distributions.png          # Bimodal / U-shaped realized LGD distributions
        ├── calibration_curves.png         # Decile calibration curves across all 6 models
        ├── downturn_calibration.png       # Normal vs. Downturn actual vs. predicted LGD
        ├── censoring_km_curves.png        # Kaplan-Meier workout curves & 2025 resolution bias
        ├── corporate_market_vs_workout.png# Raw vs. calibrated 30-day corporate market LGD
        ├── shap_summary_retail_mortgages.png
        ├── shap_summary_unsecured_loans.png
        └── shap_summary_portfolio_corporate.png
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate & validate the synthetic LGD dataset suite

```bash
python generate_lgd_data.py
```

### 3. Run the end-to-end LGD modeling & benchmarking pipeline

```bash
# Full run (6 models × 3 portfolios, IPCW censoring, corporate extras, CSVs & SHAP plots)
python run_pipeline.py

# Fast run skipping SHAP plots
python run_pipeline.py --skip-shap
```

---

## Part 1: Synthetic LGD Dataset Suite

[`generate_lgd_data.py`](generate_lgd_data.py) (`seed=42`) generates four linked datasets embedding core Basel IRB / IFRS 9 / CECL empirical properties:

- **Bimodal / Zero-and-One-Inflated Distributions**: Point masses at `LGD = 0.0` (cures / full par recoveries) and `LGD = 1.0` (total write-offs / wiped-out junior tranches), paired with Beta-distributed interior severities on `(0, 1)`.
- **Macroeconomic Cycle & Downturn LGD Linkage**: Monthly default arrival intensity increases during economic downturns (`17` downturn months out of `120`, `14.2%`), with strong downturn LGD elevation across all three portfolios.
- **Right-Censoring (`is_censored`)**: Defaults in the final 12 months (`2025-01-01` to `2025-12-31`) whose simulated workout extends past `2025-12-31` are marked `is_censored = 1` with unresolved post-default outcomes set to `NaN`.
- **Exact Cash-Flow Accounting Consistency**: For all resolved retail accounts, realized LGD strictly satisfies:
  $$\text{LGD}_{\text{realized}} = \text{clip}\!\left(\frac{\text{EAD} - \text{Recovery} + \text{Collection Costs}}{\text{EAD}},\ 0,\ 1\right)$$
- **Multi-Facility Corporate Obligors**: `3,000` defaulted facilities across `1,865` unique obligors sharing obligor fundamentals and a latent enterprise-value distress shock, separated by seniority and collateral waterfalls.

> **Safe CSV Loading Note**: [`src/data_loader.py`](src/data_loader.py) loads `data/portfolio_corporate.csv` with `keep_default_na=False, na_values=[""]` so all `1,322` literal `"None"` values in `collateral_type` are preserved as strings rather than parsed as `NaN`.

### Dataset Validation Summary (Resolved Accounts)

| Portfolio | Rows | Resolved | Censored % | Mean LGD | Median LGD | Exact `0` % | Exact `1` % | Cure % | Normal LGD | Downturn LGD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `retail_mortgages` | `10,000` | `9,344` | `6.56%` | `0.3245` | `0.2468` | `30.30%` | `8.26%` | `30.21%` | `0.2037` | `0.5893` |
| `unsecured_loans` | `15,000` | `13,997` | `6.69%` | `0.8124` | `0.9475` | `7.75%` | `32.44%` | `7.75%` | `0.7828` | `0.8859` |
| `portfolio_corporate` | `3,000` | `2,819` | `6.03%` | `0.4703` | `0.4509` | `13.80%` | `11.60%` | `13.80%` | `0.3333` | `0.6752` |

#### Interpreting Macroeconomic Sensitivity in Unsecured Retail LGD (`Corr(LGD, Unemp) = +0.164`)

In `unsecured_loans.csv`, the account-level Pearson correlation between `lgd_realized` and `macro_unemployment_at_default` is **`+0.164`**, intentionally lower than in `retail_mortgages.csv` (`HPI_YoY`: `-0.573`, `Unemp`: `+0.568`) and `portfolio_corporate.csv` (`CorpDefRate`: `+0.482`, `GDP`: `-0.476`):

1. **Upper-Boundary LGD Compression**: Without collateral, unsecured defaults cluster heavily near total loss (median LGD = `0.9475`, `32.44%` pinned at `1.0`), restricting account-level cross-sectional variance explained by a single macro factor.
2. **Idiosyncratic Dominance & Mediated Macro Effects**: Account-level recoveries are primarily governed by borrower and operational drivers (`credit_score_at_default`: `-0.495`, `debt_to_income`: `+0.380`, `collection_channel`, and borrower `employment_status`—which indirectly absorbs part of the macro unemployment shock).
3. **Strong Portfolio-Level Downturn Signal**: Aggregating to monthly default cohorts lifts the unsecured LGD–unemployment correlation to **`+0.404`** (full resolved) / **`+0.4524`** (out-of-sample test), driving a **`+10.3 percentage point` downturn LGD lift** (`0.7828` Normal vs. `0.8859` Downturn).

---

## Part 2: LGD Modeling & Benchmarking Pipeline

### Model Families (`src/models/`)

1. **`FractionalLogitLGD`** ([`fractional_logit.py`](src/models/fractional_logit.py)): Papke-Wooldridge Quasi-Binomial GLM (`Logit` link, HC3 robust covariance).
2. **`TwoStageHurdleLGD`** ([`hurdle_model.py`](src/models/hurdle_model.py)): Stage 1 `P(LGD = 0 | X)` Logistic Regression × Stage 2 `E[LGD | LGD > 0, X]` Quasi-Binomial Fractional Logit.
3. **`ZOIBModelLGD`** ([`zoib_model.py`](src/models/zoib_model.py)): Three-part Zero-and-One-Inflated Beta mixture modeling exact `0`s, exact `1`s, and continuous `(0, 1)` Beta regression fitted via exact analytic-gradient `L-BFGS-B` MLE.
4. **`LightGBMLGD` / `XGBoostLGD` / `TwoStageGBDTLGD`** ([`gbdt_models.py`](src/models/gbdt_models.py)): Bounded `[0, 1]` tree ensembles (`xentropy`, `reg:logistic`, and Two-Stage LightGBM Hurdle).

---

### Overall Out-of-Sample Benchmark (`outputs/metrics_summary.csv`)

- **Retail splits**: Stratified 80/20 on `(is_downturn, lgd_regime)`.
- **Corporate split**: `StratifiedGroupKFold` grouped on `obligor_id` (`0` obligor overlap across `1,411` train and `353` test obligors).

| Portfolio | Model | RMSE | MAE | $R^2$ | EAD-RMSE | Spearman $r$ | Mean Bias | Cal. Ratio | Monthly Cohort Corr |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Retail Mortgages** | `FractionalLogit` | `0.1988` | `0.1424` | `0.6213` | `0.1863` | `0.6915` | `+0.0048` | `1.0152` | `0.9342` |
| (`n=1,869`) | `TwoStageHurdle` | `0.2001` | `0.1429` | `0.6165` | `0.1868` | `0.6902` | `+0.0052` | `1.0163` | `0.9335` |
| | **`ZOIB`** | **`0.1973`** | `0.1397` | **`0.6269`** | **`0.1855`** | **`0.6946`** | `+0.0040` | `1.0125` | `0.9355` |
| | `LightGBM` | `0.2027` | `0.1399` | `0.6064` | `0.1887` | `0.6875` | `+0.0053` | `1.0167` | `0.9460` |
| | `XGBoost` | `0.1982` | `0.1391` | `0.6236` | `0.1861` | `0.6937` | `+0.0049` | `1.0152` | `0.9418` |
| | `TwoStageGBDT` | `0.1990` | **`0.1385`** | `0.6206` | `0.1868` | `0.6913` | `+0.0069` | `1.0216` | **`0.9520`** |
| **Unsecured Loans** | **`FractionalLogit`** | **`0.2115`** | `0.1285` | **`0.4673`** | **`0.2064`** | `0.5956` | `+0.0013` | `1.0016` | `0.6759` |
| (`n=2,800`) | **`TwoStageHurdle`** | **`0.2115`** | **`0.1283`** | `0.4670` | `0.2066` | `0.5971` | **`+0.0010`** | **`1.0012`** | `0.6756` |
| | `ZOIB` | `0.2116` | `0.1300` | `0.4664` | `0.2065` | **`0.6171`** | `-0.0028` | `0.9966` | `0.6855` |
| | `LightGBM` | `0.2150` | `0.1299` | `0.4491` | `0.2096` | `0.5916` | `+0.0028` | `1.0035` | `0.7783` |
| | `XGBoost` | `0.2125` | `0.1289` | `0.4618` | `0.2080` | `0.5927` | `+0.0012` | `1.0015` | `0.7710` |
| | `TwoStageGBDT` | `0.2140` | `0.1284` | `0.4545` | `0.2089` | `0.5950` | `+0.0046` | `1.0056` | **`0.7874`** |
| **Corporate** | `FractionalLogit` | `0.2260` | **`0.1722`** | `0.6217` | `0.2317` | `0.7770` | `-0.0055` | `0.9885` | `0.7838` |
| (`n=564`) | `TwoStageHurdle` | `0.2257` | `0.1724` | `0.6224` | `0.2308` | `0.7783` | `-0.0056` | `0.9885` | `0.7862` |
| | **`ZOIB`** | **`0.2250`** | **`0.1722`** | **`0.6248`** | **`0.2302`** | **`0.7798`** | `-0.0069` | `0.9857` | **`0.7897`** |
| | `LightGBM` | `0.2409` | `0.1799` | `0.5700` | `0.2498` | `0.7492` | **`-0.0001`** | **`0.9998`** | `0.7199` |
| | `XGBoost` | `0.2316` | `0.1742` | `0.6025` | `0.2419` | `0.7656` | `-0.0007` | `0.9985` | `0.7579` |
| | `TwoStageGBDT` | `0.2409` | `0.1822` | `0.5701` | `0.2513` | `0.7496` | `+0.0132` | `1.0274` | `0.7148` |

---

### Normal vs. Downturn Calibration (`outputs/downturn_calibration.csv`)

| Portfolio | Best Lift Model | Normal Act / Pred (Bias) | Downturn Act / Pred (Bias) | Actual vs. Pred Lift | Lift Capture |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Retail Mortgages** | `TwoStageGBDT` | `0.2000` / `0.2082` (`+0.0082`) | `0.5812` / `0.5852` (`+0.0041`) | `+0.3811` vs. `+0.3770` | **`98.9%`** |
| **Unsecured Loans** | `LightGBM` | `0.7845` / `0.7876` (`+0.0031`) | `0.8896` / `0.8916` (`+0.0021`) | `+0.1051` vs. `+0.1040` | **`99.0%`** |
| **Corporate Portfolio** | `XGBoost` | `0.3457` / `0.3449` (`-0.0008`) | `0.6888` / `0.6882` (`-0.0006`) | `+0.3432` vs. `+0.3434` | **`100.1%`** |

---

### Right-Censoring (IPCW) & Corporate Extras

- **2025 Resolution Bias (`src/censoring.py`)**: Fast cures dominate resolved defaults within the 12-month censoring window (`retail_mortgages`: `78.9%` cure rate and `0.0533` mean LGD vs. `29.1%` and `0.3308` mature). Conditional Kaplan-Meier IPCW weights upweight slower non-cure workouts (lifting 2025 Unsecured LGD from `0.7805` to `0.8052` vs. `0.8137` mature) and are benchmarked against `Naive_Exclusion` and `Mature_Only_Pre2025` in [`outputs/censoring_comparison.csv`](outputs/censoring_comparison.csv).
- **Corporate Obligor Leakage Audit (`src/corporate_extras.py`)**: Under Naive `KFold`, `LightGBM` overstates 5-fold CV $R^2$ (`0.5787` vs. `0.5672` under `Obligor_StratifiedGroupKFold`, RMSE `0.2370` vs. `0.2402`) due to multi-facility obligor leakage; full results in [`outputs/corporate_group_kfold.csv`](outputs/corporate_group_kfold.csv).
- **30-Day Market LGD -> Workout LGD Calibration**: Mapping 30-day trading-price `market_lgd` via obligor-grouped GLM cuts RMSE from `0.1369` to `0.1292` and eliminates systematic liquidity bias (`+0.0155` -> `+0.0006` overall; full results in [`outputs/corporate_market_calibration.csv`](outputs/corporate_market_calibration.csv)).

---

## Visual Outputs

### Realized LGD Distributions
![LGD Distributions](outputs/plots/lgd_distributions.png)

### Decile Calibration Curves
![Calibration Curves](outputs/plots/calibration_curves.png)

### Normal vs. Downturn Calibration
![Downturn Calibration](outputs/plots/downturn_calibration.png)

### Right-Censoring Survival Curves & 2025 Resolution Bias
![Censoring Diagnostics](outputs/plots/censoring_km_curves.png)

### Corporate Market LGD vs. Discounted Workout LGD
![Corporate Market vs Workout](outputs/plots/corporate_market_vs_workout.png)
