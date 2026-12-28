"""High-fidelity synthetic Loss Given Default (LGD) dataset suite generator.

Generates four linked credit risk datasets with fixed random seed (seed=42)
designed for training and benchmarking LGD models (Two-Stage Hurdle, Beta
Regression, Fractional Logit, XGBoost, etc.):

1. data/macro_data.csv           - Monthly macroeconomic time series (120 months, 2016-2025)
2. data/retail_mortgages.csv     - Secured retail mortgages (10,000 defaulted accounts)
3. data/unsecured_loans.csv      - Unsecured retail loans (15,000 defaulted accounts)
4. data/portfolio_corporate.csv  - Corporate / commercial facilities (3,000 defaulted facilities)

Key statistical properties modeled:
- Zero-and-one-inflated bimodal / U-shaped LGD distributions bounded on [0, 1]
- Right-censoring for recent defaults (last 12 months) still in workout
- Cyclical default arrival rates and downturn LGD stress linked to macro cycles
- Exact cash-flow accounting consistency:
      LGD = clip((EAD - Recovery + Collection_Costs) / EAD, 0, 1)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

RANDOM_SEED = 42
CUTOFF_DATE = pd.Timestamp("2025-12-31")
CENSOR_WINDOW_START = pd.Timestamp("2025-01-01")
DATA_DIR = Path(__file__).resolve().parent / "data"


# ---------------------------------------------------------------------------
# Helper Utilities
# ---------------------------------------------------------------------------

def _draw_beta_by_mean_precision(
    rng: np.random.Generator,
    mean: np.ndarray,
    precision: np.ndarray | float,
    eps: float = 1e-4,
) -> np.ndarray:
    """Draw Beta(alpha, beta) variates parameterized by mean mu and concentration phi."""
    mu = np.clip(mean, eps, 1.0 - eps)
    phi = np.maximum(precision, 1.5)
    alpha = mu * phi
    beta = (1.0 - mu) * phi
    # Use scipy.stats.beta.rvs with numpy Generator for reproducibility
    return stats.beta.rvs(alpha, beta, random_state=rng)


def _sample_cyclical_default_dates(
    rng: np.random.Generator,
    macro_df: pd.DataFrame,
    n_samples: int,
    stress_series: np.ndarray,
    sensitivity: float = 0.25,
) -> Tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Sample default dates across 2016-2025 with higher volume during macro stress.

    Returns
    -------
    default_dates : pd.DatetimeIndex
        Daily default dates (day 1-28 of sampled month).
    default_months : pd.DatetimeIndex
        Month-start timestamps matching macro_data.observation_date for joining.
    """
    z_stress = (stress_series - np.mean(stress_series)) / (np.std(stress_series) + 1e-8)
    weights = np.exp(sensitivity * z_stress)
    probs = weights / weights.sum()

    month_starts = pd.to_datetime(macro_df["observation_date"]).to_numpy()
    chosen_idx = rng.choice(len(month_starts), size=n_samples, p=probs)
    default_months = pd.DatetimeIndex(month_starts[chosen_idx])
    day_offsets = rng.integers(0, 28, size=n_samples)
    default_dates = default_months + pd.to_timedelta(day_offsets, unit="D")
    return default_dates, default_months


def _compute_resolution_and_censoring(
    default_dates: pd.DatetimeIndex,
    raw_workout_months: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply right-censoring for defaults in the last 12 months still in workout.

    Defaults occurring within [2025-01-01, 2025-12-31] whose simulated resolution
    exceeds 2025-12-31 are flagged as right-censored (`is_censored = 1`).
    Pre-2025 defaults whose long simulated workout would extend past 2025-12-31
    are capped at the observation cutoff so that `is_censored = 1` strictly
    represents recent defaults still in workout.
    """
    n = len(default_dates)
    workout_days = np.round(raw_workout_months * 30.4375).astype(int)
    sim_res_dates = default_dates + pd.to_timedelta(workout_days, unit="D")

    in_last_12m = default_dates >= CENSOR_WINDOW_START
    exceeds_cutoff = sim_res_dates > CUTOFF_DATE
    is_censored = (in_last_12m & exceeds_cutoff).astype(int)

    # Cap pre-2025 defaults at CUTOFF_DATE so all pre-2025 defaults are resolved
    capped_res_dates = pd.DatetimeIndex(
        np.where((~in_last_12m) & exceeds_cutoff, CUTOFF_DATE, sim_res_dates)
    )
    actual_months = np.maximum(
        1.0,
        np.round((capped_res_dates - default_dates).days / 30.4375, 1),
    )

    resolution_date_str = np.where(
        is_censored == 1,
        None,
        capped_res_dates.strftime("%Y-%m-%d"),
    )
    actual_months_out = np.where(is_censored == 1, np.nan, actual_months)
    return resolution_date_str, actual_months_out, is_censored


# ---------------------------------------------------------------------------
# 1. Macroeconomic Dataset
# ---------------------------------------------------------------------------

def generate_macro_data(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate 120 months (Jan 2016 - Dec 2025) of linked macroeconomic data.

    Includes an expansionary cycle, a severe simulated downturn/recession
    (2020-02 through 2021-07) with spiked unemployment, negative GDP and HPI
    growth, rate cuts, and elevated corporate defaults, followed by post-recession
    rate tightening (2022-2024) and stabilization (2025).
    """
    rng = np.random.default_rng(seed)
    n_months = 120
    dates = pd.date_range("2016-01-01", periods=n_months, freq="MS")
    t = np.arange(n_months, dtype=float)

    # Smooth recession impulse centered in late 2020 (months 49..66: Feb 2020 - Jul 2021)
    recession_shock = np.exp(-0.5 * ((t - 56.0) / 5.5) ** 2)
    # Mild secondary tightening slowdown in late 2023 (months 90..98)
    slowdown_shock = 0.35 * np.exp(-0.5 * ((t - 94.0) / 4.5) ** 2)

    # Correlated AR(1) innovations across macro series
    def ar1_noise(rho: float, sigma: float) -> np.ndarray:
        eps = rng.normal(0.0, sigma, size=n_months)
        out = np.zeros(n_months)
        for i in range(1, n_months):
            out[i] = rho * out[i - 1] + eps[i]
        return out

    common_cycle = ar1_noise(0.82, 0.25)

    # GDP growth YoY (%): normal ~2.4%, downturn dips to ~-4.5%
    gdp_growth_yoy = (
        2.5
        + 0.45 * np.sin(2.0 * np.pi * t / 72.0)
        - 6.8 * recession_shock
        - 1.6 * slowdown_shock
        + 0.7 * common_cycle
        + ar1_noise(0.65, 0.28)
    )
    gdp_growth_yoy = np.clip(gdp_growth_yoy, -6.5, 6.0)

    # Unemployment rate (%): lags GDP shock slightly (~2 months), normal ~4.1%, peak ~9.6%
    unemp_shock = np.exp(-0.5 * ((t - 58.0) / 6.2) ** 2)
    unemployment_rate = (
        4.2
        - 0.30 * np.sin(2.0 * np.pi * t / 72.0)
        + 5.3 * unemp_shock
        + 1.1 * slowdown_shock
        - 0.45 * common_cycle
        + ar1_noise(0.78, 0.14)
    )
    unemployment_rate = np.clip(unemployment_rate, 3.2, 11.5)

    # Central bank base interest rate (%): cut during downturn, hiked in 2022-2024 tightening
    rate_path = np.piecewise(
        t,
        [t < 48, (t >= 48) & (t < 72), (t >= 72) & (t < 102), t >= 102],
        [
            lambda x: 1.5 + 0.03 * x,                    # gradual hike 2016-2019
            lambda x: 0.35 + 0.15 * np.exp(-0.2 * (x - 48)),  # emergency cuts 2020-2021
            lambda x: 0.50 + 0.18 * (x - 72),            # tightening cycle 2022-mid 2024
            lambda x: 5.25 - 0.08 * (x - 102),           # easing late 2024-2025
        ],
    )
    interest_rate_base = np.clip(rate_path + ar1_noise(0.70, 0.10), 0.10, 6.50)

    # House Price Index YoY (%): normal ~+4.8%, drops to ~-9% in downturn & slows on high rates
    hpi_shock = np.exp(-0.5 * ((t - 59.0) / 6.5) ** 2)
    house_price_index_yoy = (
        4.8
        - 13.5 * hpi_shock
        - 3.8 * slowdown_shock
        - 0.45 * (interest_rate_base - 2.5)
        + 0.85 * common_cycle
        + ar1_noise(0.80, 0.45)
    )
    house_price_index_yoy = np.clip(house_price_index_yoy, -14.0, 12.5)

    # Corporate default rate index (%): baseline ~1.6%, spikes to ~6.8% in downturn
    corp_shock = np.exp(-0.5 * ((t - 57.5) / 5.8) ** 2)
    corporate_default_rate_index = (
        1.65
        + 5.1 * corp_shock
        + 1.3 * slowdown_shock
        + 0.12 * np.maximum(0.0, interest_rate_base - 3.5)
        - 0.35 * common_cycle
        + ar1_noise(0.75, 0.15)
    )
    corporate_default_rate_index = np.clip(corporate_default_rate_index, 0.75, 9.5)

    # Downturn indicator: identifies recession/downturn regime for Basel downturn LGD
    is_downturn = (
        (gdp_growth_yoy < 0.0)
        | ((unemployment_rate >= 6.5) & (house_price_index_yoy < 0.0))
    ).astype(int)

    macro_df = pd.DataFrame(
        {
            "observation_date": dates.strftime("%Y-%m-%d"),
            "gdp_growth_yoy": np.round(gdp_growth_yoy, 2),
            "unemployment_rate": np.round(unemployment_rate, 2),
            "interest_rate_base": np.round(interest_rate_base, 2),
            "house_price_index_yoy": np.round(house_price_index_yoy, 2),
            "corporate_default_rate_index": np.round(corporate_default_rate_index, 2),
            "is_downturn": is_downturn,
        }
    )
    return macro_df


# ---------------------------------------------------------------------------
# 2. Portfolio 1: Retail Mortgages
# ---------------------------------------------------------------------------

def generate_retail_mortgages(
    macro_df: pd.DataFrame,
    n_accounts: int = 10_000,
    seed: int = RANDOM_SEED + 1,
) -> pd.DataFrame:
    """Generate 10,000 defaulted retail mortgage accounts with realistic cure & LGD."""
    rng = np.random.default_rng(seed)

    # Sample cyclical default dates weighted by unemployment & HPI stress
    macro_stress = (
        macro_df["unemployment_rate"].to_numpy()
        - 0.35 * macro_df["house_price_index_yoy"].to_numpy()
    )
    default_dates, default_months = _sample_cyclical_default_dates(
        rng, macro_df, n_accounts, stress_series=macro_stress, sensitivity=0.35
    )

    macro_lookup = macro_df.set_index("observation_date")
    month_keys = default_months.strftime("%Y-%m-%d")
    macro_unemp = macro_lookup.loc[month_keys, "unemployment_rate"].to_numpy()
    macro_hpi = macro_lookup.loc[month_keys, "house_price_index_yoy"].to_numpy()
    is_downturn = macro_lookup.loc[month_keys, "is_downturn"].to_numpy()

    # Categorical collateral & geographic characteristics
    regions = np.array(["Northeast", "Midwest", "South", "West", "Southwest"])
    region = rng.choice(regions, size=n_accounts, p=[0.20, 0.18, 0.27, 0.22, 0.13])

    property_types = np.array(["Single Family", "Condo", "Multi-Family"])
    property_type = rng.choice(property_types, size=n_accounts, p=[0.68, 0.21, 0.11])

    lien_position = rng.choice(["1st", "2nd"], size=n_accounts, p=[0.86, 0.14])

    # Borrower & loan seasoning features
    origination_score = np.clip(
        rng.normal(668, 56, size=n_accounts)
        - np.where(lien_position == "2nd", 18, 0)
        - 4.0 * is_downturn,
        500,
        820,
    ).round().astype(int)

    months_on_book = np.clip(
        rng.gamma(shape=2.6, scale=18.0, size=n_accounts),
        6,
        180,
    ).round().astype(int)

    # Property value at origination (USD), varying by region and property type
    region_val_mult = pd.Series(region).map(
        {"Northeast": 1.25, "West": 1.38, "South": 0.92, "Midwest": 0.78, "Southwest": 1.00}
    ).to_numpy()
    prop_val_mult = pd.Series(property_type).map(
        {"Single Family": 1.00, "Condo": 0.82, "Multi-Family": 1.32}
    ).to_numpy()

    property_value_at_origination = np.clip(
        rng.lognormal(mean=12.60, sigma=0.42, size=n_accounts)
        * region_val_mult
        * prop_val_mult,
        80_000,
        2_500_000,
    )
    property_value_at_origination = np.round(property_value_at_origination / 100.0) * 100.0

    # Origination LTV and Current LTV (CLTV for 2nd liens), driven by HPI & amortization
    orig_ltv_1st = np.clip(rng.beta(8.5, 2.2, size=n_accounts) * 0.98 + 0.05, 0.45, 0.98)
    orig_ltv_2nd = np.clip(rng.beta(10.0, 1.5, size=n_accounts) * 0.95 + 0.15, 0.70, 1.05)
    orig_ltv = np.where(lien_position == "1st", orig_ltv_1st, orig_ltv_2nd)

    # Amortization reduces balance over time; HPI drop increases current LTV
    amort_factor = np.clip(1.0 - 0.0018 * months_on_book, 0.62, 1.0)
    hpi_price_index_ratio = np.clip(
        1.0
        + 0.016 * macro_hpi * np.minimum(months_on_book / 18.0, 2.2)
        + rng.normal(0.0, 0.08, size=n_accounts),
        0.62,
        1.55,
    )
    current_property_value = property_value_at_origination * hpi_price_index_ratio
    current_ltv = np.clip(orig_ltv * amort_factor / hpi_price_index_ratio, 0.30, 1.48)

    # Exposure at Default (EAD): full mortgage balance for 1st lien, junior slice for 2nd lien
    second_lien_share = rng.uniform(0.14, 0.28, size=n_accounts)
    ead = np.where(
        lien_position == "1st",
        current_ltv * current_property_value,
        second_lien_share * current_property_value,
    )
    ead = np.round(np.clip(ead, 15_000.0, 2_200_000.0), 2)

    # --- Stage 1: Cure Model (Target overall cure rate ~28-32%) ---
    cure_logit = (
        -1.18
        - 2.20 * (current_ltv - 0.85)
        + 0.0080 * (origination_score - 665)
        + 0.0050 * (months_on_book - 45)
        - 0.65 * (lien_position == "2nd").astype(float)
        + 0.20 * (property_type == "Single Family").astype(float)
        + 0.045 * macro_hpi
        - 0.12 * (macro_unemp - 5.0)
        - 0.22 * is_downturn
    )
    cure_prob = expit(cure_logit)
    latent_cure = rng.binomial(n=1, p=cure_prob)

    # --- Workout Duration & Right-Censoring ---
    # Judicial foreclosure states (Northeast/Midwest) have longer workout durations
    region_time_addon = pd.Series(region).map(
        {"Northeast": 5.5, "Midwest": 2.5, "West": 1.0, "South": 0.0, "Southwest": -0.5}
    ).to_numpy()
    raw_workout_months = np.where(
        latent_cure == 1,
        np.clip(rng.gamma(shape=3.0, scale=1.7, size=n_accounts), 1.5, 11.0),
        np.clip(
            rng.gamma(shape=5.0, scale=2.7, size=n_accounts)
            + region_time_addon
            + 3.5 * is_downturn,
            6.0,
            38.0,
        ),
    )

    resolution_date_str, time_to_resolution_months, is_censored = (
        _compute_resolution_and_censoring(default_dates, raw_workout_months)
    )
    resolved_mask = is_censored == 0

    # --- Stage 2: Severity / Recovery & Collection Costs (Non-Cured Accounts) ---
    # Fire-sale haircut on collateral value
    prop_haircut = pd.Series(property_type).map(
        {"Single Family": 0.24, "Condo": 0.30, "Multi-Family": 0.29}
    ).to_numpy()
    hpi_stress_haircut = np.maximum(0.0, -macro_hpi) * 0.010
    haircut = np.clip(
        prop_haircut
        + hpi_stress_haircut
        + 0.045 * is_downturn
        + rng.normal(0.0, 0.075, size=n_accounts),
        0.08,
        0.58,
    )

    # Discount factor for time value of money during workout (~7.5% annual discount rate)
    workout_years = np.where(resolved_mask, time_to_resolution_months / 12.0, raw_workout_months / 12.0)
    discount_rate = 0.075 + 0.015 * is_downturn
    discount_factor = 1.0 / ((1.0 + discount_rate) ** workout_years)

    # Foreclosure & legal collection costs (% of EAD)
    region_cost_addon = pd.Series(region).map(
        {"Northeast": 0.032, "Midwest": 0.015, "West": 0.008, "South": 0.005, "Southwest": 0.004}
    ).to_numpy()
    non_cure_cost_pct = np.clip(
        0.055
        + 0.0024 * (workout_years * 12.0)
        + region_cost_addon
        + 0.015 * is_downturn
        + rng.normal(0.0, 0.018, size=n_accounts),
        0.030,
        0.25,
    )
    cure_cost_pct = rng.uniform(0.003, 0.010, size=n_accounts)

    # Realized discounted gross recovery proceeds
    net_sale_value = current_property_value * (1.0 - haircut) * discount_factor
    # 1st lien recovers up to sale proceeds; 2nd lien only recovers residual above senior lien
    senior_lien_balance = np.maximum(0.0, current_ltv * current_property_value - ead)
    gross_collateral_recovery = np.where(
        lien_position == "1st",
        net_sale_value,
        np.maximum(0.0, net_sale_value - senior_lien_balance),
    )

    # Stochastic workout efficiency around structural collateral recovery (Beta-like dispersion)
    structural_rec_ratio = np.clip(gross_collateral_recovery / ead, 0.02, 1.05)
    efficiency_noise = _draw_beta_by_mean_precision(
        rng,
        mean=np.clip(0.84 - 0.08 * is_downturn - 0.05 * (lien_position == "2nd"), 0.50, 0.90),
        precision=8.5,
    )
    # Add occasional severe property damage / abandoned collateral tail -> LGD = 1.0
    total_loss_prob = expit(
        -4.1
        + 2.4 * (current_ltv - 0.95)
        + 1.9 * (lien_position == "2nd").astype(float)
        + 0.6 * is_downturn
        - 0.06 * macro_hpi
    )
    total_loss_flag = rng.binomial(n=1, p=total_loss_prob)

    non_cure_costs = np.round(ead * non_cure_cost_pct, 2)
    non_cure_recovery = np.where(
        total_loss_flag == 1,
        np.round(ead * rng.uniform(0.0, 0.03, size=n_accounts), 2),
        np.round(ead * structural_rec_ratio * (0.42 + 0.60 * efficiency_noise), 2),
    )
    # Cap recovery at EAD + costs (borrower keeps surplus equity on foreclosure)
    non_cure_recovery = np.minimum(non_cure_recovery, np.round(ead + non_cure_costs, 2))

    # Combine cured vs non-cured cash flows
    cure_costs = np.round(ead * cure_cost_pct, 2)
    cure_recovery = np.round(ead + cure_costs, 2)  # full cure -> exact LGD = 0.0

    collection_costs_full = np.where(latent_cure == 1, cure_costs, non_cure_costs)
    recovery_amount_full = np.where(latent_cure == 1, cure_recovery, non_cure_recovery)

    lgd_full = np.clip(
        (ead - recovery_amount_full + collection_costs_full) / ead,
        0.0,
        1.0,
    )
    lgd_full = np.round(lgd_full, 6)
    # Ensure exact 0.0 for cured accounts without floating point artifacts
    lgd_full = np.where(latent_cure == 1, 0.0, lgd_full)

    # Mask workout outcomes for right-censored accounts
    cure_flag_out = pd.Series(np.where(resolved_mask, latent_cure, np.nan), dtype="Int64")
    recovery_out = np.where(resolved_mask, recovery_amount_full, np.nan)
    costs_out = np.where(resolved_mask, collection_costs_full, np.nan)
    lgd_out = np.where(resolved_mask, lgd_full, np.nan)

    df = pd.DataFrame(
        {
            "account_id": [f"MTG_{i:06d}" for i in range(1, n_accounts + 1)],
            "default_date": default_dates.strftime("%Y-%m-%d"),
            "resolution_date": resolution_date_str,
            "ead": ead,
            "property_value_at_origination": np.round(property_value_at_origination, 2),
            "current_ltv": np.round(current_ltv, 4),
            "property_type": property_type,
            "region": region,
            "lien_position": lien_position,
            "origination_score": origination_score,
            "months_on_book": months_on_book,
            "time_to_resolution_months": time_to_resolution_months,
            "macro_unemployment_at_default": macro_unemp,
            "macro_hpi_yoy_at_default": macro_hpi,
            "cure_flag": cure_flag_out,
            "recovery_amount": recovery_out,
            "collection_costs": costs_out,
            "lgd_realized": lgd_out,
            "is_censored": is_censored,
        }
    )
    return df


# ---------------------------------------------------------------------------
# 3. Portfolio 2: Unsecured Retail Loans
# ---------------------------------------------------------------------------

def generate_unsecured_loans(
    macro_df: pd.DataFrame,
    n_accounts: int = 15_000,
    seed: int = RANDOM_SEED + 2,
) -> pd.DataFrame:
    """Generate 15,000 defaulted unsecured retail accounts (high severity, bimodal LGD)."""
    rng = np.random.default_rng(seed)

    # Cyclical default dates driven by unemployment and base interest rate
    macro_stress = (
        macro_df["unemployment_rate"].to_numpy()
        + 0.35 * macro_df["interest_rate_base"].to_numpy()
    )
    default_dates, default_months = _sample_cyclical_default_dates(
        rng, macro_df, n_accounts, stress_series=macro_stress, sensitivity=0.32
    )

    macro_lookup = macro_df.set_index("observation_date")
    month_keys = default_months.strftime("%Y-%m-%d")
    macro_unemp = macro_lookup.loc[month_keys, "unemployment_rate"].to_numpy()
    macro_rate = macro_lookup.loc[month_keys, "interest_rate_base"].to_numpy()
    is_downturn = macro_lookup.loc[month_keys, "is_downturn"].to_numpy()

    # Product mix & EAD
    product_type = rng.choice(
        ["Personal Loan", "Credit Card", "Overdraft"],
        size=n_accounts,
        p=[0.38, 0.45, 0.17],
    )
    ead_pl = np.clip(rng.lognormal(mean=9.35, sigma=0.60, size=n_accounts), 2_000, 60_000)
    ead_cc = np.clip(rng.lognormal(mean=8.65, sigma=0.72, size=n_accounts), 600, 35_000)
    ead_od = np.clip(rng.lognormal(mean=7.45, sigma=0.65, size=n_accounts), 250, 10_000)
    ead = np.select(
        [product_type == "Personal Loan", product_type == "Credit Card"],
        [ead_pl, ead_cc],
        default=ead_od,
    )
    ead = np.round(ead, 2)

    # Employment status linked to macro unemployment cycle
    unemp_prob = np.clip(0.14 + 0.028 * (macro_unemp - 4.5), 0.10, 0.36)
    u_emp = rng.random(size=n_accounts)
    employment_status = np.where(
        u_emp < unemp_prob,
        "Unemployed",
        np.where(
            u_emp < unemp_prob + 0.14,
            "Self-Employed",
            np.where(u_emp < unemp_prob + 0.21, "Retired", "Employed"),
        ),
    )

    # Borrower risk profile at default
    emp_score_adj = pd.Series(employment_status).map(
        {"Employed": 12, "Retired": 18, "Self-Employed": -5, "Unemployed": -38}
    ).to_numpy()
    credit_score_at_default = np.clip(
        rng.normal(545, 62, size=n_accounts) + emp_score_adj,
        350,
        740,
    ).round().astype(int)

    debt_to_income = np.clip(
        0.44
        + 0.0011 * (550 - credit_score_at_default)
        + np.where(employment_status == "Unemployed", 0.12, 0.0)
        + 0.015 * (macro_rate - 2.5)
        + rng.normal(0.0, 0.10, size=n_accounts),
        0.12,
        0.95,
    )
    debt_to_income = np.round(debt_to_income, 4)

    # Days past due at default (90-180+) and seasoning
    days_past_due_at_default = np.clip(
        90 + rng.exponential(scale=24.0, size=n_accounts),
        90,
        180,
    ).round().astype(int)

    months_on_book = np.clip(
        rng.gamma(shape=2.2, scale=14.0, size=n_accounts),
        3,
        120,
    ).round().astype(int)

    # Collection channel assignment driven by collectability
    channel_score = (
        0.012 * (credit_score_at_default - 545)
        - 0.025 * (days_past_due_at_default - 110)
        - 0.8 * (employment_status == "Unemployed").astype(float)
        + rng.normal(0.0, 0.85, size=n_accounts)
    )
    collection_channel = np.where(
        channel_score > 0.35,
        "In-house",
        np.where(channel_score > -0.55, "External Agency", "Debt Sale"),
    )

    # --- Stage 1: Cure Model (Target overall cure rate ~6-9%) ---
    cure_logit = (
        -3.15
        + 0.011 * (credit_score_at_default - 545)
        - 2.40 * (debt_to_income - 0.45)
        - 0.022 * (days_past_due_at_default - 105)
        - 0.95 * (employment_status == "Unemployed").astype(float)
        + 0.85 * (collection_channel == "In-house").astype(float)
        - 2.60 * (collection_channel == "Debt Sale").astype(float)
        - 0.15 * (macro_unemp - 5.0)
        - 0.08 * (macro_rate - 2.5)
        - 0.25 * is_downturn
    )
    latent_cure = rng.binomial(n=1, p=expit(cure_logit))

    # --- Workout Duration & Right-Censoring ---
    raw_workout_months = np.select(
        [
            latent_cure == 1,
            collection_channel == "Debt Sale",
            collection_channel == "In-house",
        ],
        [
            np.clip(rng.gamma(2.2, 1.5, size=n_accounts), 1.0, 7.0),
            np.clip(rng.gamma(3.0, 1.8, size=n_accounts), 2.5, 11.0),
            np.clip(rng.gamma(4.0, 2.8, size=n_accounts) + 1.5 * is_downturn, 4.0, 24.0),
        ],
        default=np.clip(
            rng.gamma(4.5, 3.2, size=n_accounts) + 2.0 * is_downturn, 5.0, 28.0
        ),
    )

    resolution_date_str, _, is_censored = _compute_resolution_and_censoring(
        default_dates, raw_workout_months
    )
    resolved_mask = is_censored == 0

    # --- Stage 2: High-Severity LGD with Heavy Clustering at 0.85-1.0 ---
    # Complete write-off (zero recovery -> exact LGD = 1.0)
    zero_rec_logit = (
        -0.55
        - 0.0085 * (credit_score_at_default - 545)
        + 1.85 * (debt_to_income - 0.45)
        + 0.015 * (days_past_due_at_default - 110)
        + 0.80 * (employment_status == "Unemployed").astype(float)
        + 0.16 * (macro_unemp - 5.0)
        + 0.07 * (macro_rate - 2.5)
        + 0.30 * is_downturn
        - 0.35 * (collection_channel == "In-house").astype(float)
        - 2.20 * (collection_channel == "Debt Sale").astype(float)  # debt buyers pay pennies on dollar
    )
    zero_rec_flag = rng.binomial(n=1, p=expit(zero_rec_logit))

    # Partial gross recovery rate (for non-cured, non-zero-recovery accounts)
    # Channel-specific recovery baselines:
    # - Debt Sale: ~8-16% gross recovery -> LGD ~0.85-0.93
    # - External Agency: ~10-28% gross recovery with ~22% contingency fee
    # - In-house: ~18-45% gross recovery with low direct cost
    base_rec_logit = (
        -1.55
        + 0.0075 * (credit_score_at_default - 545)
        - 1.45 * (debt_to_income - 0.45)
        - 0.011 * (days_past_due_at_default - 110)
        - 0.50 * (employment_status == "Unemployed").astype(float)
        + 0.15 * (product_type == "Personal Loan").astype(float)
        - 0.15 * (product_type == "Overdraft").astype(float)
        - 0.13 * (macro_unemp - 5.0)
        - 0.06 * (macro_rate - 2.5)
        - 0.25 * is_downturn
        + 0.65 * (collection_channel == "In-house").astype(float)
        - 0.55 * (collection_channel == "Debt Sale").astype(float)
    )
    mean_gross_rec = np.clip(expit(base_rec_logit), 0.04, 0.55)
    # Debt sale has tighter dispersion around market sale price (6-18 cents on the dollar)
    rec_precision = np.where(collection_channel == "Debt Sale", 28.0, 6.5)
    gross_rec_rate = _draw_beta_by_mean_precision(rng, mean=mean_gross_rec, precision=rec_precision)

    # Apply zero-recovery write-offs
    gross_rec_rate = np.where(zero_rec_flag == 1, 0.0, gross_rec_rate)
    non_cure_recovery = np.round(ead * gross_rec_rate, 2)

    # Collection costs by channel
    inhouse_cost = ead * rng.uniform(0.015, 0.045, size=n_accounts)
    external_cost = 0.22 * non_cure_recovery + ead * rng.uniform(0.010, 0.025, size=n_accounts)
    sale_cost = ead * rng.uniform(0.008, 0.020, size=n_accounts)
    non_cure_costs = np.select(
        [collection_channel == "In-house", collection_channel == "External Agency"],
        [inhouse_cost, external_cost],
        default=sale_cost,
    )
    non_cure_costs = np.round(non_cure_costs, 2)

    # Cured accounts recover full EAD + modest servicing cost -> exact LGD = 0.0
    cure_costs = np.round(ead * rng.uniform(0.003, 0.010, size=n_accounts), 2)
    cure_recovery = np.round(ead + cure_costs, 2)

    collection_costs_full = np.where(latent_cure == 1, cure_costs, non_cure_costs)
    recovery_amount_full = np.where(latent_cure == 1, cure_recovery, non_cure_recovery)

    lgd_full = np.clip(
        (ead - recovery_amount_full + collection_costs_full) / ead,
        0.0,
        1.0,
    )
    lgd_full = np.where(latent_cure == 1, 0.0, np.round(lgd_full, 6))

    # Mask workout outcomes for right-censored rows
    cure_flag_out = pd.Series(np.where(resolved_mask, latent_cure, np.nan), dtype="Int64")
    recovery_out = np.where(resolved_mask, recovery_amount_full, np.nan)
    costs_out = np.where(resolved_mask, collection_costs_full, np.nan)
    lgd_out = np.where(resolved_mask, lgd_full, np.nan)

    df = pd.DataFrame(
        {
            "account_id": [f"UNS_{i:06d}" for i in range(1, n_accounts + 1)],
            "default_date": default_dates.strftime("%Y-%m-%d"),
            "resolution_date": resolution_date_str,
            "ead": ead,
            "product_type": product_type,
            "credit_score_at_default": credit_score_at_default,
            "debt_to_income": debt_to_income,
            "employment_status": employment_status,
            "days_past_due_at_default": days_past_due_at_default,
            "months_on_book": months_on_book,
            "collection_channel": collection_channel,
            "macro_unemployment_at_default": macro_unemp,
            "macro_interest_rate_at_default": macro_rate,
            "cure_flag": cure_flag_out,
            "recovery_amount": recovery_out,
            "collection_costs": costs_out,
            "lgd_realized": lgd_out,
            "is_censored": is_censored,
        }
    )
    return df


# ---------------------------------------------------------------------------
# 4. Portfolio 3: Corporate / Commercial Portfolio
# ---------------------------------------------------------------------------

def generate_corporate_portfolio(
    macro_df: pd.DataFrame,
    n_facilities: int = 3_000,
    seed: int = RANDOM_SEED + 3,
) -> pd.DataFrame:
    """Generate 3,000 defaulted corporate facilities across ~1,850 obligors.

    Captures capital-structure seniority waterfalls, collateral coverage,
    multi-facility obligor correlation, macro PD-LGD linkage, and both
    discounted workout LGD and 30-day post-default market LGD.
    """
    rng = np.random.default_rng(seed)

    # Create obligor-to-facility mapping (1-3 facilities per obligor totaling 3,000)
    fac_counts = []
    total = 0
    while total < n_facilities:
        c = int(rng.choice([1, 2, 3], p=[0.52, 0.34, 0.14]))
        c = min(c, n_facilities - total)
        fac_counts.append(c)
        total += c
    n_obligors = len(fac_counts)
    obligor_idx = np.repeat(np.arange(n_obligors), fac_counts)
    obligor_ids = np.array([f"OBL_{i + 1:05d}" for i in obligor_idx])

    # Obligor-level cyclical default dates driven by corporate default rate index
    corp_stress = macro_df["corporate_default_rate_index"].to_numpy()
    obl_default_dates, obl_default_months = _sample_cyclical_default_dates(
        rng, macro_df, n_obligors, stress_series=corp_stress, sensitivity=0.45
    )

    macro_lookup = macro_df.set_index("observation_date")
    obl_month_keys = obl_default_months.strftime("%Y-%m-%d")
    obl_gdp = macro_lookup.loc[obl_month_keys, "gdp_growth_yoy"].to_numpy()
    obl_def_rate = macro_lookup.loc[obl_month_keys, "corporate_default_rate_index"].to_numpy()
    obl_downturn = macro_lookup.loc[obl_month_keys, "is_downturn"].to_numpy()

    # Obligor-level firm fundamentals
    sectors = np.array(["Energy", "Tech", "Retail", "Real Estate", "Manufacturing", "Healthcare"])
    obl_sector = rng.choice(sectors, size=n_obligors, p=[0.16, 0.14, 0.22, 0.15, 0.21, 0.12])

    obl_revenue = np.clip(
        rng.lognormal(mean=19.2, sigma=1.15, size=n_obligors),  # ~$220M median, $15M-$6B
        15_000_000.0,
        6_000_000_000.0,
    )
    obl_revenue = np.round(obl_revenue, 2)

    sector_lev_shift = pd.Series(obl_sector).map(
        {
            "Energy": 0.9,
            "Retail": 0.8,
            "Real Estate": 1.1,
            "Manufacturing": 0.3,
            "Tech": -0.4,
            "Healthcare": 0.2,
        }
    ).to_numpy()
    obl_debt_to_ebitda = np.clip(
        rng.normal(6.2, 2.0, size=n_obligors) + sector_lev_shift + 0.7 * obl_downturn,
        2.0,
        15.0,
    )
    obl_icr = np.clip(
        2.3 - 0.26 * obl_debt_to_ebitda - 0.35 * obl_downturn + rng.normal(0.0, 0.55, size=n_obligors),
        -2.5,
        4.5,
    )
    # Shared unobserved obligor enterprise-value distress shock
    obl_distress_shock = rng.normal(0.0, 0.45, size=n_obligors)

    # Expand obligor attributes to facility level
    default_dates = obl_default_dates[obligor_idx]
    macro_gdp = obl_gdp[obligor_idx]
    macro_def_rate = obl_def_rate[obligor_idx]
    is_downturn = obl_downturn[obligor_idx]
    industry_sector = obl_sector[obligor_idx]
    firm_size_revenue = obl_revenue[obligor_idx]
    debt_to_ebitda = np.round(obl_debt_to_ebitda[obligor_idx], 2)
    interest_coverage_ratio = np.round(obl_icr[obligor_idx], 2)
    firm_shock = obl_distress_shock[obligor_idx]

    # Facility type (larger firms more likely to have Corporate Bonds)
    log_rev_z = (np.log(firm_size_revenue) - 19.2) / 1.15
    bond_prob = expit(-1.05 + 0.55 * log_rev_z)
    revolver_prob = (1.0 - bond_prob) * 0.40
    u_fac = rng.random(size=n_facilities)
    facility_type = np.where(
        u_fac < bond_prob,
        "Corporate Bond",
        np.where(u_fac < bond_prob + revolver_prob, "Revolving Credit", "Term Loan"),
    )

    # Seniority realistic to facility type
    u_sen = rng.random(size=n_facilities)
    seniority = np.select(
        [
            facility_type == "Revolving Credit",
            facility_type == "Term Loan",
        ],
        [
            np.where(u_sen < 0.82, "Senior Secured", "Senior Unsecured"),
            np.where(u_sen < 0.62, "Senior Secured", np.where(u_sen < 0.92, "Senior Unsecured", "Subordinated")),
        ],
        default=np.where(
            u_sen < 0.18, "Senior Secured", np.where(u_sen < 0.72, "Senior Unsecured", "Subordinated")
        ),
    )

    # Collateral type & collateral coverage ratio
    is_secured = seniority == "Senior Secured"
    collateral_type = np.full(n_facilities, "None", dtype=object)
    sector_coll_probs = {
        "Real Estate": [0.78, 0.10, 0.12],
        "Manufacturing": [0.22, 0.50, 0.28],
        "Energy": [0.20, 0.60, 0.20],
        "Retail": [0.28, 0.22, 0.50],
        "Tech": [0.12, 0.28, 0.60],
        "Healthcare": [0.25, 0.30, 0.45],
    }
    coll_choices = np.array(["Real Estate", "Equipment", "Receivables"])
    for sec, probs in sector_coll_probs.items():
        mask = is_secured & (industry_sector == sec)
        if np.any(mask):
            collateral_type[mask] = rng.choice(coll_choices, size=int(mask.sum()), p=probs)

    coll_base = pd.Series(collateral_type).map(
        {"Real Estate": 1.08, "Receivables": 0.95, "Equipment": 0.80, "None": 0.0}
    ).to_numpy()
    collateral_coverage_ratio = np.where(
        is_secured,
        np.clip(
            coll_base - 0.10 * is_downturn + rng.normal(0.0, 0.26, size=n_facilities),
            0.25,
            1.75,
        ),
        0.0,
    )
    collateral_coverage_ratio = np.round(collateral_coverage_ratio, 4)

    # Facility EAD proportional to firm revenue & facility type
    fac_ead_share = np.select(
        [facility_type == "Corporate Bond", facility_type == "Term Loan"],
        [rng.uniform(0.08, 0.28, size=n_facilities), rng.uniform(0.05, 0.20, size=n_facilities)],
        default=rng.uniform(0.03, 0.12, size=n_facilities),
    )
    ead = np.round(np.clip(firm_size_revenue * fac_ead_share, 500_000.0, 350_000_000.0), 2)

    # --- Workout Duration & Right-Censoring ---
    raw_workout_months = np.clip(
        rng.gamma(shape=4.5, scale=3.4, size=n_facilities)
        + 4.0 * is_downturn
        + np.where(seniority == "Subordinated", 3.0, 0.0)
        - np.where(facility_type == "Revolving Credit", 2.0, 0.0),
        4.0,
        40.0,
    )
    resolution_date_str, _, is_censored = _compute_resolution_and_censoring(
        default_dates, raw_workout_months
    )
    resolved_mask = is_censored == 0

    # --- Workout LGD: Zero-and-One-Inflated Beta Driven by Seniority, Collateral, Macro ---
    sen_effect = pd.Series(seniority).map(
        {"Senior Secured": -0.68, "Senior Unsecured": 0.15, "Subordinated": 1.15}
    ).to_numpy()
    sec_effect = pd.Series(industry_sector).map(
        {
            "Real Estate": -0.25,
            "Healthcare": -0.18,
            "Energy": 0.05,
            "Manufacturing": 0.00,
            "Tech": 0.22,
            "Retail": 0.30,
        }
    ).to_numpy()
    coll_quality = pd.Series(collateral_type).map(
        {"Real Estate": -0.20, "Receivables": -0.14, "Equipment": -0.05, "None": 0.0}
    ).to_numpy()

    # Latent severity index
    severity_index = (
        0.02
        + sen_effect
        + sec_effect
        + coll_quality
        - 0.85 * np.minimum(collateral_coverage_ratio, 1.5)
        + 0.085 * (debt_to_ebitda - 6.5)
        - 0.12 * interest_coverage_ratio
        - 0.08 * log_rev_z
        + 0.22 * (macro_def_rate - 2.5)
        - 0.09 * (macro_gdp - 2.0)
        + 0.32 * is_downturn
        + firm_shock
    )

    # Full par recovery (LGD = 0.0): ~14-17% overall, concentrated in well-secured senior debt
    zero_lgd_logit = (
        -2.75
        - 0.95 * severity_index
        + 0.45 * (facility_type == "Revolving Credit").astype(float)
    )
    is_zero_lgd = rng.binomial(n=1, p=expit(zero_lgd_logit))

    # Total wipeout (LGD = 1.0): ~9-12% overall, concentrated in Subordinated & downturns
    one_lgd_logit = (
        -2.70
        + 1.00 * severity_index
        + 0.55 * (seniority == "Subordinated").astype(float)
    )
    is_one_lgd = np.where(is_zero_lgd == 1, 0, rng.binomial(n=1, p=expit(one_lgd_logit)))

    # Continuous interior LGD from Beta distribution
    interior_mean = np.clip(expit(severity_index), 0.08, 0.94)
    interior_lgd = _draw_beta_by_mean_precision(rng, mean=interior_mean, precision=5.5)

    latent_workout_lgd = np.where(
        is_zero_lgd == 1,
        0.0,
        np.where(is_one_lgd == 1, 1.0, np.round(interior_lgd, 6)),
    )

    # --- Market LGD (30-day post-default trading price proxy) ---
    # Observed primarily for Corporate Bonds (~92%) and large syndicated Term Loans (~25%),
    # provided at least 30 days elapsed before CUTOFF_DATE.
    has_30d_window = default_dates <= (CUTOFF_DATE - pd.Timedelta(days=30))
    has_market_quote = has_30d_window & (
        ((facility_type == "Corporate Bond") & (rng.random(n_facilities) < 0.92))
        | ((facility_type == "Term Loan") & (firm_size_revenue > 250_000_000) & (rng.random(n_facilities) < 0.25))
    )
    # Market LGD reflects 30-day trading price expectations (correlated ~0.82-0.86 with ultimate workout LGD)
    market_liquidity_premium = 0.025 + 0.055 * is_downturn
    raw_market_lgd = np.clip(
        0.85 * latent_workout_lgd
        + 0.15 * interior_mean
        + market_liquidity_premium
        + rng.normal(0.0, 0.16, size=n_facilities),
        0.02,
        0.99,
    )
    market_lgd = np.where(has_market_quote, np.round(raw_market_lgd, 6), np.nan)

    # Mask workout_lgd and lgd_realized for right-censored facilities
    workout_lgd = np.where(resolved_mask, latent_workout_lgd, np.nan)
    lgd_realized = np.where(resolved_mask, latent_workout_lgd, np.nan)

    df = pd.DataFrame(
        {
            "facility_id": [f"CORP_FAC_{i:05d}" for i in range(1, n_facilities + 1)],
            "obligor_id": obligor_ids,
            "default_date": default_dates.strftime("%Y-%m-%d"),
            "resolution_date": resolution_date_str,
            "ead": ead,
            "facility_type": facility_type,
            "seniority": seniority,
            "collateral_type": collateral_type,
            "collateral_coverage_ratio": collateral_coverage_ratio,
            "industry_sector": industry_sector,
            "debt_to_ebitda": debt_to_ebitda,
            "interest_coverage_ratio": interest_coverage_ratio,
            "firm_size_revenue": firm_size_revenue,
            "macro_gdp_at_default": macro_gdp,
            "macro_default_rate_at_default": macro_def_rate,
            "workout_lgd": workout_lgd,
            "market_lgd": market_lgd,
            "lgd_realized": lgd_realized,
            "is_censored": is_censored,
        }
    )
    return df


# ---------------------------------------------------------------------------
# 5. Validation & Diagnostic Summary
# ---------------------------------------------------------------------------

def validate_and_summarize(
    macro_df: pd.DataFrame,
    mortgages_df: pd.DataFrame,
    unsecured_df: pd.DataFrame,
    corporate_df: pd.DataFrame,
) -> None:
    """Run data integrity assertions and print quantitative LGD diagnostics."""
    print("=" * 88)
    print("LGD SYNTHETIC DATASET SUITE - VALIDATION & DIAGNOSTIC SUMMARY")
    print("=" * 88)

    # --- 1. Null / Integrity Assertions ---
    assert macro_df.isna().sum().sum() == 0, "macro_data.csv contains unexpected NaNs!"

    intentional_nulls = {
        "retail_mortgages": {
            "resolution_date",
            "time_to_resolution_months",
            "cure_flag",
            "recovery_amount",
            "collection_costs",
            "lgd_realized",
        },
        "unsecured_loans": {
            "resolution_date",
            "cure_flag",
            "recovery_amount",
            "collection_costs",
            "lgd_realized",
        },
        "portfolio_corporate": {
            "resolution_date",
            "workout_lgd",
            "market_lgd",
            "lgd_realized",
        },
    }

    portfolios: Dict[str, pd.DataFrame] = {
        "retail_mortgages": mortgages_df,
        "unsecured_loans": unsecured_df,
        "portfolio_corporate": corporate_df,
    }

    for name, df in portfolios.items():
        # Verify zero NaNs in all predictor columns
        predictor_cols = [c for c in df.columns if c not in intentional_nulls[name]]
        bad_nulls = df[predictor_cols].isna().sum()
        bad_nulls = bad_nulls[bad_nulls > 0]
        assert len(bad_nulls) == 0, f"{name} has unexpected NaNs in predictors: {bad_nulls.to_dict()}"

        # Verify resolved rows have zero NaNs in lgd_realized and bounds [0, 1]
        resolved = df[df["is_censored"] == 0]
        censored = df[df["is_censored"] == 1]
        assert resolved["lgd_realized"].isna().sum() == 0, f"{name}: resolved rows missing lgd_realized"
        assert censored["lgd_realized"].isna().all(), f"{name}: censored rows should have NaN lgd_realized"
        assert resolved["lgd_realized"].between(0.0, 1.0).all(), f"{name}: LGD out of [0, 1]"

        # Verify cash-flow accounting identity where applicable
        if {"recovery_amount", "collection_costs"}.issubset(df.columns):
            calc_lgd = np.clip(
                (resolved["ead"] - resolved["recovery_amount"] + resolved["collection_costs"])
                / resolved["ead"],
                0.0,
                1.0,
            )
            max_diff = float(np.max(np.abs(calc_lgd - resolved["lgd_realized"])))
            assert max_diff < 1e-4, f"{name}: cash-flow LGD mismatch (max_diff={max_diff})"

    print("[PASS] Zero unexpected NaNs across all predictor columns in all 4 datasets.")
    print("[PASS] All resolved LGDs strictly bounded in [0, 1]; censored rows properly masked.")
    print("[PASS] Cash-flow accounting identity LGD = clip((EAD - Recovery + Costs) / EAD, 0, 1) verified.")

    # --- 2. Macroeconomic Summary ---
    downturn_months = int(macro_df["is_downturn"].sum())
    print("\n--- Macroeconomic Time Series (macro_data.csv) ---")
    print(
        f"Rows: {len(macro_df)} months "
        f"({macro_df['observation_date'].iloc[0]} to {macro_df['observation_date'].iloc[-1]}) | "
        f"Downturn Months: {downturn_months} ({downturn_months / len(macro_df) * 100:.1f}%)"
    )
    macro_by_regime = macro_df.groupby("is_downturn")[
        [
            "gdp_growth_yoy",
            "unemployment_rate",
            "interest_rate_base",
            "house_price_index_yoy",
            "corporate_default_rate_index",
        ]
    ].mean().round(2)
    macro_by_regime.index = ["Normal (0)", "Downturn (1)"]
    print(macro_by_regime.to_string())

    # --- 3. Portfolio Summary Table ---
    summary_rows = []
    macro_downturn_map = macro_df.set_index("observation_date")["is_downturn"]

    for name, df in portfolios.items():
        resolved = df[df["is_censored"] == 0].copy()
        lgd = resolved["lgd_realized"]
        month_key = resolved["default_date"].str.slice(0, 7) + "-01"
        resolved["is_downturn"] = month_key.map(macro_downturn_map).to_numpy()

        cure_rate = (
            float(resolved["cure_flag"].mean() * 100.0)
            if "cure_flag" in resolved.columns
            else float((lgd == 0.0).mean() * 100.0)
        )
        summary_rows.append(
            {
                "Portfolio": name,
                "Rows": len(df),
                "Resolved": len(resolved),
                "Censored %": round(df["is_censored"].mean() * 100.0, 2),
                "Mean LGD": round(lgd.mean(), 4),
                "Median LGD": round(lgd.median(), 4),
                "Std LGD": round(lgd.std(), 4),
                "Exact 0 %": round((lgd == 0.0).mean() * 100.0, 2),
                "Exact 1 %": round((lgd == 1.0).mean() * 100.0, 2),
                "Cure %": round(cure_rate, 2),
                "Normal LGD": round(resolved.loc[resolved["is_downturn"] == 0, "lgd_realized"].mean(), 4),
                "Downturn LGD": round(resolved.loc[resolved["is_downturn"] == 1, "lgd_realized"].mean(), 4),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    print("\n--- Portfolio LGD Summary Table (Resolved Accounts) ---")
    print(summary_df.to_string(index=False))

    # --- 4. Distribution Percentiles ---
    print("\n--- LGD Distribution Percentiles (Resolved Accounts) ---")
    pct_rows = []
    for name, df in portfolios.items():
        lgd = df.loc[df["is_censored"] == 0, "lgd_realized"]
        q = lgd.quantile([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        pct_rows.append(
            {
                "Portfolio": name,
                "P05": round(q[0.05], 3),
                "P10": round(q[0.10], 3),
                "P25": round(q[0.25], 3),
                "P50": round(q[0.50], 3),
                "P75": round(q[0.75], 3),
                "P90": round(q[0.90], 3),
                "P95": round(q[0.95], 3),
            }
        )
    print(pd.DataFrame(pct_rows).to_string(index=False))

    # --- 5. Domain Relationships & Macro Correlations ---
    print("\n--- Key Domain & Macroeconomic Correlations ---")
    m_res = mortgages_df[mortgages_df["is_censored"] == 0]
    print(
        f"Retail Mortgages | Corr(LGD, current_ltv) = {m_res['lgd_realized'].corr(m_res['current_ltv']):+.3f} | "
        f"Corr(LGD, HPI_YoY) = {m_res['lgd_realized'].corr(m_res['macro_hpi_yoy_at_default']):+.3f} | "
        f"Corr(LGD, Unemp) = {m_res['lgd_realized'].corr(m_res['macro_unemployment_at_default']):+.3f}"
    )
    print(
        "  Mean LGD by Lien Position:",
        m_res.groupby("lien_position")["lgd_realized"].mean().round(4).to_dict(),
    )

    u_res = unsecured_df[unsecured_df["is_censored"] == 0]
    # Note: Account-level Corr(LGD, Unemp) (~+0.16) is lower than mortgage/corporate due to
    # upper-boundary LGD compression and borrower-level variance, while monthly cohort-level
    # average LGD exhibits a strong macro correlation (~+0.40) and ~+10 pp downturn lift.
    print(
        f"Unsecured Loans  | Corr(LGD, score) = {u_res['lgd_realized'].corr(u_res['credit_score_at_default']):+.3f} | "
        f"Corr(LGD, DTI) = {u_res['lgd_realized'].corr(u_res['debt_to_income']):+.3f} | "
        f"Corr(LGD, Unemp) = {u_res['lgd_realized'].corr(u_res['macro_unemployment_at_default']):+.3f}"
    )
    print(
        "  Mean LGD by Channel:      ",
        u_res.groupby("collection_channel")["lgd_realized"].mean().round(4).to_dict(),
    )

    c_res = corporate_df[corporate_df["is_censored"] == 0]
    c_both = c_res.dropna(subset=["market_lgd"])
    print(
        f"Corporate Loans  | Corr(LGD, coll_cov) = {c_res['lgd_realized'].corr(c_res['collateral_coverage_ratio']):+.3f} | "
        f"Corr(LGD, CorpDefRate) = {c_res['lgd_realized'].corr(c_res['macro_default_rate_at_default']):+.3f} | "
        f"Corr(LGD, GDP) = {c_res['lgd_realized'].corr(c_res['macro_gdp_at_default']):+.3f}"
    )
    print(
        f"  Market LGD populated: {corporate_df['market_lgd'].notna().sum()} / {len(corporate_df)} "
        f"({corporate_df['market_lgd'].notna().mean() * 100:.1f}%) | "
        f"Corr(workout_lgd, market_lgd) = {c_both['workout_lgd'].corr(c_both['market_lgd']):+.3f}"
    )
    print(
        "  Mean LGD by Seniority:    ",
        c_res.groupby("seniority")["lgd_realized"].mean().round(4).to_dict(),
    )
    print("=" * 88)


def main() -> None:
    """Generate, validate, and export the full synthetic LGD dataset suite."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    macro_df = generate_macro_data(seed=RANDOM_SEED)
    mortgages_df = generate_retail_mortgages(macro_df, n_accounts=10_000, seed=RANDOM_SEED + 1)
    unsecured_df = generate_unsecured_loans(macro_df, n_accounts=15_000, seed=RANDOM_SEED + 2)
    corporate_df = generate_corporate_portfolio(macro_df, n_facilities=3_000, seed=RANDOM_SEED + 3)

    validate_and_summarize(macro_df, mortgages_df, unsecured_df, corporate_df)

    outputs = {
        "macro_data.csv": macro_df,
        "retail_mortgages.csv": mortgages_df,
        "unsecured_loans.csv": unsecured_df,
        "portfolio_corporate.csv": corporate_df,
    }
    for filename, df in outputs.items():
        path = DATA_DIR / filename
        df.to_csv(path, index=False)
        print(f"Saved {path} ({len(df):,} rows, {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
