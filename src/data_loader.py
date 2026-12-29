"""Safe CSV loading, macroeconomic joins, leak-free feature engineering, and splits."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    DATA_DIR,
    MACRO_FILENAME,
    OBSERVATION_CUTOFF,
    PORTFOLIO_SPECS,
    RANDOM_SEED,
    TEST_SIZE,
    PortfolioSpec,
)


def load_macro_data() -> pd.DataFrame:
    """Load monthly macroeconomic time series from data/macro_data.csv."""
    path = DATA_DIR / MACRO_FILENAME
    df = pd.read_csv(path)
    df["observation_date"] = pd.to_datetime(df["observation_date"])
    df["default_month"] = df["observation_date"].dt.strftime("%Y-%m")
    return df


def _engineer_features(df: pd.DataFrame, portfolio_name: str) -> pd.DataFrame:
    """Create leak-free domain features strictly known at default date."""
    out = df.copy()
    out["log_ead"] = np.log1p(out["ead"].astype(float))

    if portfolio_name == "retail_mortgages":
        out["underwater_excess"] = np.maximum(0.0, out["current_ltv"] - 1.0)
        out["is_underwater"] = (out["current_ltv"] > 1.0).astype(float)
        out["ltv_x_hpi"] = out["current_ltv"] * out["macro_hpi_yoy_at_default"]
        out["ead_to_orig_value"] = out["ead"] / np.maximum(
            out["property_value_at_origination"], 1.0
        )

    elif portfolio_name == "unsecured_loans":
        out["dti_x_rate"] = out["debt_to_income"] * out["macro_interest_rate_at_default"]
        out["score_x_dti"] = out["credit_score_at_default"] * (1.0 - out["debt_to_income"])
        out["dpd_over_120"] = np.maximum(0.0, out["days_past_due_at_default"] - 120.0)

    elif portfolio_name == "portfolio_corporate":
        out["log_revenue"] = np.log1p(out["firm_size_revenue"].astype(float))
        out["ead_to_revenue"] = out["ead"] / np.maximum(out["firm_size_revenue"], 1.0)
        out["coll_cov_capped"] = np.minimum(out["collateral_coverage_ratio"], 1.0)
        out["leverage_x_macro_def"] = (
            out["debt_to_ebitda"] * out["macro_default_rate_at_default"]
        )

    return out


def load_portfolio(
    portfolio_name: str,
    macro_df: pd.DataFrame | None = None,
) -> Tuple[pd.DataFrame, PortfolioSpec]:
    """Safely load a portfolio CSV, join macro regime flags, and engineer features.

    Preserves literal 'None' in corporate `collateral_type` by disabling pandas'
    default NA parsing and explicitly casting numeric columns.
    """
    if portfolio_name not in PORTFOLIO_SPECS:
        raise ValueError(f"Unknown portfolio '{portfolio_name}'.")

    spec = PORTFOLIO_SPECS[portfolio_name]
    path = DATA_DIR / spec.filename

    if spec.keep_literal_none:
        df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    else:
        df = pd.read_csv(path)

    # Parse dates cleanly
    df["default_date"] = pd.to_datetime(df["default_date"])
    df["resolution_date"] = pd.to_datetime(df["resolution_date"], errors="coerce")
    df["default_month"] = df["default_date"].dt.strftime("%Y-%m")
    df["default_year"] = df["default_date"].dt.year

    # Ensure numeric types for outcome & predictor columns when keep_default_na=False
    numeric_candidates = [
        "ead",
        "property_value_at_origination",
        "current_ltv",
        "origination_score",
        "months_on_book",
        "time_to_resolution_months",
        "macro_unemployment_at_default",
        "macro_hpi_yoy_at_default",
        "macro_interest_rate_at_default",
        "credit_score_at_default",
        "debt_to_income",
        "days_past_due_at_default",
        "cure_flag",
        "recovery_amount",
        "collection_costs",
        "collateral_coverage_ratio",
        "debt_to_ebitda",
        "interest_coverage_ratio",
        "firm_size_revenue",
        "macro_gdp_at_default",
        "macro_default_rate_at_default",
        "workout_lgd",
        "market_lgd",
        "lgd_realized",
        "is_censored",
    ]
    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["is_censored"] = df["is_censored"].astype(int)

    # Join macro downturn flag (strictly matched on default month)
    if macro_df is None:
        macro_df = load_macro_data()

    macro_cols = macro_df[["default_month", "is_downturn"]].drop_duplicates()
    df = df.merge(macro_cols, on="default_month", how="left")
    df["is_downturn"] = df["is_downturn"].astype(int)

    # Compute observed workout/censoring duration in months for survival / IPCW analysis
    cutoff_ts = pd.Timestamp(OBSERVATION_CUTOFF)
    end_dates = df["resolution_date"].fillna(cutoff_ts)
    df["observed_duration_months"] = np.maximum(
        0.5,
        np.round((end_dates - df["default_date"]).dt.days / 30.4375, 2),
    )

    # Unified binary cure / exact-zero indicator (NaN for censored rows)
    resolved_mask = df["is_censored"] == 0
    if spec.cure_col and spec.cure_col in df.columns:
        df["is_cure"] = df[spec.cure_col].astype(float)
    else:
        df["is_cure"] = np.where(
            resolved_mask,
            (df[spec.target_col] == 0.0).astype(float),
            np.nan,
        )

    df = _engineer_features(df, portfolio_name)

    # Sanity verification: zero NaNs in modeling predictors
    missing_predictors = df[spec.all_features].isna().sum()
    missing_predictors = missing_predictors[missing_predictors > 0]
    if len(missing_predictors) > 0:
        raise ValueError(
            f"Unexpected NaNs in predictors for {portfolio_name}: {missing_predictors.to_dict()}"
        )

    return df, spec


def make_train_test_split(
    df: pd.DataFrame,
    spec: PortfolioSpec,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split resolved observations into leak-free train/test sets.

    - Retail portfolios: Stratified by (is_downturn, lgd_regime) so both splits
      preserve downturn incidence and zero/one point masses.
    - Corporate portfolio: StratifiedGroupKFold grouped by `obligor_id` and
      stratified by `is_downturn` so no obligor leaks across train and test.
    """
    resolved = df[df["is_censored"] == 0].reset_index(drop=True)
    y = resolved[spec.target_col].to_numpy()
    lgd_regime = np.where(y == 0.0, 0, np.where(y == 1.0, 2, 1))
    strat_key = resolved["is_downturn"].to_numpy() * 3 + lgd_regime

    if spec.group_col is not None:
        n_splits = max(2, int(round(1.0 / test_size)))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, test_idx = next(
            sgkf.split(resolved, resolved["is_downturn"], groups=resolved[spec.group_col])
        )
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(sss.split(resolved, strat_key))

    train_df = resolved.iloc[train_idx].reset_index(drop=True)
    test_df = resolved.iloc[test_idx].reset_index(drop=True)
    return train_df, test_df


def build_preprocessor(
    spec: PortfolioSpec,
    drop_first: bool = True,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric & categorical features."""
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(
        drop="first" if drop_first else None,
        handle_unknown="ignore",
        sparse_output=False,
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, spec.numeric_features),
            ("cat", cat_transformer, spec.categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
