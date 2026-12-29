"""Central configuration for paths, seeds, schemas, and cutoff dates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"

RANDOM_SEED = 42
TEST_SIZE = 0.20
N_SPLITS_CV = 5

OBSERVATION_CUTOFF = "2025-12-31"
CENSOR_WINDOW_START = "2025-01-01"
MACRO_FILENAME = "macro_data.csv"


@dataclass(frozen=True)
class PortfolioSpec:
    """Schema and modeling specification for a single LGD portfolio."""

    name: str
    display_name: str
    filename: str
    id_col: str
    group_col: Optional[str]
    target_col: str
    ead_col: str
    cure_col: Optional[str]
    numeric_features: List[str]
    categorical_features: List[str]
    primary_macro_col: str
    keep_literal_none: bool = False

    @property
    def all_features(self) -> List[str]:
        return self.numeric_features + self.categorical_features


PORTFOLIO_SPECS: Dict[str, PortfolioSpec] = {
    "retail_mortgages": PortfolioSpec(
        name="retail_mortgages",
        display_name="Retail Mortgages",
        filename="retail_mortgages.csv",
        id_col="account_id",
        group_col=None,
        target_col="lgd_realized",
        ead_col="ead",
        cure_col="cure_flag",
        numeric_features=[
            "ead",
            "log_ead",
            "property_value_at_origination",
            "current_ltv",
            "underwater_excess",
            "is_underwater",
            "ltv_x_hpi",
            "ead_to_orig_value",
            "origination_score",
            "months_on_book",
            "macro_unemployment_at_default",
            "macro_hpi_yoy_at_default",
        ],
        categorical_features=[
            "property_type",
            "region",
            "lien_position",
        ],
        primary_macro_col="macro_hpi_yoy_at_default",
    ),
    "unsecured_loans": PortfolioSpec(
        name="unsecured_loans",
        display_name="Unsecured Retail Loans",
        filename="unsecured_loans.csv",
        id_col="account_id",
        group_col=None,
        target_col="lgd_realized",
        ead_col="ead",
        cure_col="cure_flag",
        numeric_features=[
            "ead",
            "log_ead",
            "credit_score_at_default",
            "debt_to_income",
            "dti_x_rate",
            "score_x_dti",
            "days_past_due_at_default",
            "dpd_over_120",
            "months_on_book",
            "macro_unemployment_at_default",
            "macro_interest_rate_at_default",
        ],
        categorical_features=[
            "product_type",
            "employment_status",
            "collection_channel",
        ],
        primary_macro_col="macro_unemployment_at_default",
    ),
    "portfolio_corporate": PortfolioSpec(
        name="portfolio_corporate",
        display_name="Corporate Portfolio",
        filename="portfolio_corporate.csv",
        id_col="facility_id",
        group_col="obligor_id",
        target_col="lgd_realized",
        ead_col="ead",
        cure_col=None,
        numeric_features=[
            "ead",
            "log_ead",
            "collateral_coverage_ratio",
            "coll_cov_capped",
            "debt_to_ebitda",
            "interest_coverage_ratio",
            "firm_size_revenue",
            "log_revenue",
            "ead_to_revenue",
            "leverage_x_macro_def",
            "macro_gdp_at_default",
            "macro_default_rate_at_default",
        ],
        categorical_features=[
            "facility_type",
            "seniority",
            "collateral_type",
            "industry_sector",
        ],
        primary_macro_col="macro_default_rate_at_default",
        keep_literal_none=True,
    ),
}
