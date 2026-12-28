# LGD Portfolios — Synthetic Loss Given Default Dataset Suite

A reproducible, high-fidelity synthetic credit risk dataset suite designed for training, validating, and benchmarking **Loss Given Default (LGD)** models across secured retail, unsecured retail, and corporate portfolios linked to a 10-year macroeconomic cycle.

Designed for benchmarking standard Basel IRB / IFRS 9 / CECL LGD modeling architectures: **Two-Stage Hurdle Models**, **Beta Regression / Zero-and-One-Inflated Beta (ZOIB)**, **Fractional Logit**, **XGBoost / LightGBM**, and **Right-Censoring / Incomplete Workout Adjustments**.

---

## Project Structure

```text
lgd-portfolios/
├── generate_lgd_data.py             # Reproducible LGD dataset suite generator (seed=42)
├── requirements.txt                 # Python dependencies (numpy, pandas, scipy)
├── README.md                        # Full methodology, schemas, and validation summary
└── data/
    ├── macro_data.csv               # 120 monthly macro observations (Jan 2016 – Dec 2025)
    ├── retail_mortgages.csv         # 10,000 defaulted retail mortgages (Portfolio 1)
    ├── unsecured_loans.csv          # 15,000 defaulted unsecured retail loans (Portfolio 2)
    └── portfolio_corporate.csv      # 3,000 defaulted corporate facilities (Portfolio 3)
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate & validate all four linked datasets

```bash
python generate_lgd_data.py
```

Running [`generate_lgd_data.py`](generate_lgd_data.py) with `seed=42` deterministically regenerates all four CSVs in `data/`, runs automated integrity assertions (null checks, `[0, 1]` bounds, right-censoring masks, and exact cash-flow accounting), and prints full quantitative diagnostics.

---

## Statistical & Quantitative Architecture

[`generate_lgd_data.py`](generate_lgd_data.py) embeds core empirical credit risk behaviors into the data-generating process:

- **Bimodal / Zero-and-One-Inflated Distributions**: Realistic point masses at `LGD = 0.0` (cures and full par recoveries) and `LGD = 1.0` (complete write-offs and wiped-out junior tranches), paired with Beta-distributed interior severities on `(0, 1)`.
- **Macroeconomic Cycle & Downturn LGD Linkage**: Monthly default arrival rates scale cyclically with macro stress, and downturn periods (`is_downturn = 1`) elevate LGD severity across all three portfolios to support Basel downturn LGD estimation.
- **Right-Censoring (`is_censored`)**: Defaults occurring in the last 12 months (`2025-01-01` to `2025-12-31`) whose simulated workout extends past the observation cutoff (`2025-12-31`) are marked `is_censored = 1`, with unresolved post-default outcomes (`resolution_date`, `lgd_realized`, `cure_flag`, `recovery_amount`, `collection_costs`, `workout_lgd`) intentionally set to `NaN` to avoid look-ahead leakage.
- **Exact Cash-Flow Accounting Consistency**: For all resolved retail accounts (`retail_mortgages.csv` and `unsecured_loans.csv`), realized LGD strictly satisfies:
  $$\text{LGD}_{\text{realized}} = \text{clip}\!\left(\frac{\text{EAD} - \text{Recovery} + \text{Collection Costs}}{\text{EAD}},\ 0,\ 1\right)$$
- **Multi-Facility Corporate Obligors**: Corporate facilities (`3,000` facilities across `1,865` obligors) share obligor-level fundamentals and a common latent enterprise-value distress shock, separated by capital-structure seniority and collateral waterfalls.

---

## Dataset Schemas

### 1. Macroeconomic Time Series (`data/macro_data.csv` — 120 rows, 7 columns)

Monthly macroeconomic time series spanning **Jan 2016 – Dec 2025** with AR(1) innovations, a severe simulated downturn/recession (`17` downturn months, `14.2%` of timeline), and a post-recession rate tightening cycle:

- `observation_date` (`YYYY-MM-DD`, month-start join key)
- `gdp_growth_yoy` (%)
- `unemployment_rate` (%)
- `interest_rate_base` (%)
- `house_price_index_yoy` (%)
- `corporate_default_rate_index` (%)
- `is_downturn` (`0` = Normal, `1` = Downturn)

| Macro Regime | Months | GDP YoY (%) | Unemployment (%) | Base Rate (%) | HPI YoY (%) | Corp. Default Index (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal (`0`)** | `103` | `+2.36` | `4.41` | `2.76` | `+3.85` | `1.80` |
| **Downturn (`1`)** | `17` | `-2.62` | `8.36` | `0.30` | `-4.81` | `5.37` |

---

### 2. Portfolio 1 — Retail Mortgages (`data/retail_mortgages.csv` — 10,000 rows, 19 columns)

Secured residential mortgages featuring realistic cure rates (`~30.2%`), LTV and HPI sensitivity, lien-position waterfalls (`1st` vs. `2nd`), and regional judicial-foreclosure workout timelines:

- **Identifiers & Dates**: `account_id`, `default_date`, `resolution_date`
- **Exposure & Collateral**: `ead`, `property_value_at_origination`, `current_ltv`, `property_type` (`Single Family`, `Condo`, `Multi-Family`), `region` (`Northeast`, `Midwest`, `South`, `West`, `Southwest`), `lien_position` (`1st`, `2nd`)
- **Borrower & Macro**: `origination_score`, `months_on_book`, `time_to_resolution_months`, `macro_unemployment_at_default`, `macro_hpi_yoy_at_default`
- **Workout Outcomes & Censoring**: `cure_flag`, `recovery_amount`, `collection_costs`, `lgd_realized`, `is_censored`

---

### 3. Portfolio 2 — Unsecured Retail Loans (`data/unsecured_loans.csv` — 15,000 rows, 18 columns)

High-severity unsecured consumer defaults featuring low cure rates (`~7.8%`), heavy mass clustered near `LGD = 0.85–1.0`, and channel-specific recovery economics:

- **Identifiers & Dates**: `account_id`, `default_date`, `resolution_date`
- **Exposure & Borrower**: `ead`, `product_type` (`Personal Loan`, `Credit Card`, `Overdraft`), `credit_score_at_default`, `debt_to_income`, `employment_status` (`Employed`, `Self-Employed`, `Unemployed`, `Retired`), `days_past_due_at_default`, `months_on_book`, `collection_channel` (`In-house`, `External Agency`, `Debt Sale`)
- **Macro**: `macro_unemployment_at_default`, `macro_interest_rate_at_default`
- **Workout Outcomes & Censoring**: `cure_flag`, `recovery_amount`, `collection_costs`, `lgd_realized`, `is_censored`

---

### 4. Portfolio 3 — Corporate / Commercial (`data/portfolio_corporate.csv` — 3,000 rows, 19 columns)

Defaulted commercial facilities across `1,865` unique obligors modeling seniority, collateral coverage, discounted workout LGD, and 30-day post-default trading price LGD:

- **Identifiers & Dates**: `facility_id`, `obligor_id`, `default_date`, `resolution_date`
- **Facility & Collateral**: `ead`, `facility_type` (`Term Loan`, `Revolving Credit`, `Corporate Bond`), `seniority` (`Senior Secured`, `Senior Unsecured`, `Subordinated`), `collateral_type` (`Real Estate`, `Equipment`, `Receivables`, `None`), `collateral_coverage_ratio`
- **Obligor & Macro**: `industry_sector` (`Energy`, `Tech`, `Retail`, `Real Estate`, `Manufacturing`, `Healthcare`), `debt_to_ebitda`, `interest_coverage_ratio`, `firm_size_revenue`, `macro_gdp_at_default`, `macro_default_rate_at_default`
- **Workout, Market LGD & Censoring**: `workout_lgd`, `market_lgd` (populated for `90.2%` of Corporate Bonds and `9.4%` of large Term Loans; intentionally `NaN` otherwise), `lgd_realized`, `is_censored`

> **Loading tip (`pandas`)**: When loading `data/portfolio_corporate.csv` with `pandas.read_csv`, pass `keep_default_na=False, na_values=[""]` so the literal category `"None"` in `collateral_type` is preserved as a string rather than parsed as `NaN`.

---

## Validation Diagnostics (Seed = 42, Resolved Accounts)

### Portfolio Summary Table

| Portfolio | Rows | Resolved | Censored % | Mean LGD | Median LGD | Std LGD | Exact `0` % | Exact `1` % | Cure % | Normal LGD | Downturn LGD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `retail_mortgages` | `10,000` | `9,344` | `6.56%` | `0.3245` | `0.2468` | `0.3234` | `30.30%` | `8.26%` | `30.21%` | `0.2037` | `0.5893` |
| `unsecured_loans` | `15,000` | `13,997` | `6.69%` | `0.8124` | `0.9475` | `0.2894` | `7.75%` | `32.44%` | `7.75%` | `0.7828` | `0.8859` |
| `portfolio_corporate` | `3,000` | `2,819` | `6.03%` | `0.4703` | `0.4509` | `0.3652` | `13.80%` | `11.60%` | `13.80%` | `0.3333` | `0.6752` |

### LGD Distribution Percentiles

| Portfolio | P05 | P10 | P25 | P50 | P75 | P90 | P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `retail_mortgages` | `0.000` | `0.000` | `0.000` | `0.247` | `0.559` | `0.813` | `1.000` |
| `unsecured_loans` | `0.000` | `0.371` | `0.763` | `0.948` | `1.000` | `1.000` | `1.000` |
| `portfolio_corporate` | `0.000` | `0.000` | `0.095` | `0.451` | `0.821` | `1.000` | `1.000` |

### Key Domain & Macroeconomic Relationships

- **Retail Mortgages**: `Corr(LGD, current_ltv) = +0.678` | `Corr(LGD, HPI_YoY) = -0.573` | `Corr(LGD, Unemp) = +0.568`
  - Mean LGD by Lien Position: `1st` = **`0.2707`**, `2nd` = **`0.6743`**
- **Unsecured Loans**: `Corr(LGD, score) = -0.495` | `Corr(LGD, DTI) = +0.380` | `Corr(LGD, Unemp) = +0.164`
  - Mean LGD by Collection Channel: `In-house` = **`0.6035`**, `External Agency` = **`0.8828`**, `Debt Sale` = **`0.9501`**
- **Corporate Portfolio**: `Corr(LGD, collateral_coverage_ratio) = -0.562` | `Corr(LGD, CorpDefRate) = +0.482` | `Corr(LGD, GDP) = -0.476` | `Corr(workout_lgd, market_lgd) = +0.924`
  - Mean LGD by Seniority: `Senior Secured` = **`0.2951`**, `Senior Unsecured` = **`0.6454`**, `Subordinated` = **`0.8355`**

### Interpreting Macroeconomic Sensitivity in Unsecured Retail LGD (`Corr(LGD, Unemp) = +0.164`)

In `unsecured_loans.csv`, the account-level Pearson correlation between `lgd_realized` and `macro_unemployment_at_default` is **`+0.164`**, which is intentionally lower than the macro correlations observed in `retail_mortgages.csv` (`HPI_YoY`: `-0.573`, `Unemp`: `+0.568`) and `portfolio_corporate.csv` (`CorpDefRate`: `+0.482`, `GDP`: `-0.476`). This behavior is intentional and reflects empirical unsecured credit risk dynamics:

1. **Upper-Boundary LGD Compression**: Without collateral, unsecured defaults cluster heavily near total loss (median LGD = `0.9475`, with `32.44%` pinned at `1.0`). This ceiling limits how much cross-sectional variance a single macro variable can explain at the individual account level, unlike mortgages where house-price movements revalue collateral across the entire portfolio.
2. **Idiosyncratic Dominance & Mediated Macro Effects**: Account-level recovery outcomes are governed primarily by borrower and operational drivers (`credit_score_at_default`: `-0.495`, `debt_to_income`: `+0.380`, `collection_channel`, and borrower `employment_status`). Part of the macroeconomic unemployment shock is also absorbed *indirectly* through higher individual unemployment incidence during downturns.
3. **Strong Portfolio-Level Downturn Signal**: Despite a modest loan-level Pearson correlation (`+0.164`), aggregating to monthly default cohorts yields a **`+0.404` correlation** between average unsecured LGD and unemployment, driving a **`+10.3 percentage point` downturn LGD lift** (`0.7828` in normal periods vs. `0.8859` in downturns).

---

## Suggested LGD Modeling Benchmarks

- **Two-Stage Hurdle Model**: Logistic regression or GBDT for `P(cure | X)` (Stage 1) combined with Beta Regression or GBDT for `E[LGD | cure = 0, X]` (Stage 2).
- **Zero-and-One-Inflated Beta (ZOIB) / Fractional Logit**: Direct modeling of bounded `[0, 1]` targets with point masses at `0` and `1`.
- **Gradient Boosted Trees (`XGBoost` / `LightGBM`)**: Captures non-linear interactions (`current_ltv × macro_hpi_yoy_at_default`, `seniority × collateral_coverage_ratio`, `collection_channel × credit_score_at_default`).
- **Right-Censoring Adjustment**: Benchmark naive exclusion of `is_censored == 1` against survival or incomplete-workout weighting methods.
