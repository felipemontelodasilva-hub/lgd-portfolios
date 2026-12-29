"""End-to-end LGD modeling, censoring, evaluation, and corporate analytics pipeline.

Runs six LGD model families (Fractional Logit, Two-Stage Hurdle, ZOIB, LightGBM,
XGBoost, and Two-Stage GBDT) across all three portfolios, performs Kaplan-Meier
IPCW censoring comparisons, runs Corporate Obligor GroupKFold and market_lgd
calibration, and exports CSV reports and diagnostic plots to outputs/.
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.censoring import (
    compare_censoring_strategies,
    diagnose_resolution_bias,
    plot_censoring_diagnostics,
)
from src.config import (
    OUTPUTS_DIR,
    PLOTS_DIR,
    PORTFOLIO_SPECS,
    RANDOM_SEED,
    PortfolioSpec,
)
from src.corporate_extras import (
    run_market_lgd_calibration,
    run_obligor_group_kfold,
)
from src.data_loader import load_macro_data, load_portfolio, make_train_test_split
from src.evaluation import (
    compute_downturn_calibration,
    compute_lgd_metrics,
    plot_calibration_curves,
    plot_downturn_calibration,
    plot_lgd_distributions,
    plot_shap_summary,
)
from src.models import (
    FractionalLogitLGD,
    LightGBMLGD,
    TwoStageGBDTLGD,
    TwoStageHurdleLGD,
    XGBoostLGD,
    ZOIBModelLGD,
)


def build_models(spec: PortfolioSpec, seed: int = RANDOM_SEED) -> list:
    """Instantiate all six LGD model families for a given portfolio."""
    return [
        FractionalLogitLGD(spec=spec),
        TwoStageHurdleLGD(spec=spec, seed=seed),
        ZOIBModelLGD(spec=spec, seed=seed),
        LightGBMLGD(spec=spec, seed=seed),
        XGBoostLGD(spec=spec, seed=seed),
        TwoStageGBDTLGD(spec=spec, seed=seed),
    ]


def run_pipeline(skip_shap: bool = False) -> None:
    """Execute the full LGD benchmark pipeline and save all outputs."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print("LGD PORTFOLIOS — END-TO-END MODELING & BENCHMARKING PIPELINE (seed=42)")
    print("=" * 92)

    macro_df = load_macro_data()

    portfolio_dfs: Dict[str, Tuple[pd.DataFrame, PortfolioSpec]] = {}
    predictions_by_portfolio: Dict[str, Tuple[PortfolioSpec, np.ndarray, Dict[str, np.ndarray]]] = {}
    metrics_rows: List[Dict[str, object]] = []
    downturn_rows: List[Dict[str, object]] = []
    censoring_frames: List[pd.DataFrame] = []
    bias_rows: List[Dict[str, float]] = []

    for pname in PORTFOLIO_SPECS:
        df, spec = load_portfolio(pname, macro_df=macro_df)
        portfolio_dfs[pname] = (df, spec)
        train_df, test_df = make_train_test_split(df, spec=spec, seed=RANDOM_SEED)

        X_train = train_df[spec.all_features]
        y_train = train_df[spec.target_col].to_numpy(dtype=float)
        X_test = test_df[spec.all_features]
        y_test = test_df[spec.target_col].to_numpy(dtype=float)

        print(
            f"\n[{spec.display_name}] Total={len(df):,} | Resolved Train={len(train_df):,} | "
            f"Resolved Test={len(test_df):,} | Censored={int(df['is_censored'].sum()):,}"
        )

        model_preds: Dict[str, np.ndarray] = {}
        lgb_fitted = None

        for model in build_models(spec, seed=RANDOM_SEED):
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            model_preds[model.name] = preds

            if isinstance(model, LightGBMLGD):
                lgb_fitted = model

            m_row = compute_lgd_metrics(test_df, preds, spec=spec, model_name=model.name)
            dt_row = compute_downturn_calibration(test_df, preds, spec=spec, model_name=model.name)
            metrics_rows.append(m_row)
            downturn_rows.append(dt_row)

            print(
                f"  - {model.name:<16} | RMSE={m_row['rmse']:.4f} | MAE={m_row['mae']:.4f} | "
                f"R2={m_row['r2']:.4f} | EAD-RMSE={m_row['ead_weighted_rmse']:.4f} | "
                f"Bias={m_row['mean_bias']:+.4f} | DT Lift={dt_row['lift_capture_pct']:5.1f}%"
            )

        predictions_by_portfolio[pname] = (spec, y_test, model_preds)

        # SHAP summary plot for LightGBM
        if not skip_shap and lgb_fitted is not None:
            shap_path = PLOTS_DIR / f"shap_summary_{pname}.png"
            plot_shap_summary(lgb_fitted, X_test, spec=spec, save_path=shap_path, seed=RANDOM_SEED)

        # Right-censoring bias diagnosis & IPCW vs. Naive strategy comparison
        bias_rows.append(diagnose_resolution_bias(df, spec=spec))
        censoring_frames.append(
            compare_censoring_strategies(df, train_df, test_df, spec=spec, seed=RANDOM_SEED)
        )

    # Save primary comparison CSVs
    metrics_df = pd.DataFrame(metrics_rows)
    downturn_df = pd.DataFrame(downturn_rows)
    censoring_df = pd.concat(censoring_frames, ignore_index=True)
    bias_df = pd.DataFrame(bias_rows)

    metrics_df.to_csv(OUTPUTS_DIR / "metrics_summary.csv", index=False)
    downturn_df.to_csv(OUTPUTS_DIR / "downturn_calibration.csv", index=False)
    censoring_df.to_csv(OUTPUTS_DIR / "censoring_comparison.csv", index=False)

    # Generate core diagnostic plots
    plot_lgd_distributions(portfolio_dfs, PLOTS_DIR / "lgd_distributions.png")
    plot_calibration_curves(predictions_by_portfolio, PLOTS_DIR / "calibration_curves.png")
    plot_downturn_calibration(downturn_df, PORTFOLIO_SPECS, PLOTS_DIR / "downturn_calibration.png")
    plot_censoring_diagnostics(portfolio_dfs, bias_df, PLOTS_DIR / "censoring_km_curves.png")

    # Corporate-specific analytics: Obligor GroupKFold & Market LGD calibration
    corp_df, corp_spec = portfolio_dfs["portfolio_corporate"]
    print("\n--- Corporate Extras: Obligor GroupKFold Leakage Audit (5-Fold CV) ---")
    corp_cv_df = run_obligor_group_kfold(corp_df, corp_spec, seed=RANDOM_SEED)
    corp_cv_df.to_csv(OUTPUTS_DIR / "corporate_group_kfold.csv", index=False)
    print(corp_cv_df.to_string(index=False))

    print("\n--- Corporate Extras: 30-Day Market LGD -> Workout LGD Calibration ---")
    market_cal_df, spread_stats = run_market_lgd_calibration(
        corp_df,
        save_plot_path=PLOTS_DIR / "corporate_market_vs_workout.png",
        seed=RANDOM_SEED,
    )
    market_cal_df.to_csv(OUTPUTS_DIR / "corporate_market_calibration.csv", index=False)
    print(market_cal_df.to_string(index=False))

    print("\n--- Right-Censoring Resolution Bias Diagnosis (2025 Cohort) ---")
    print(bias_df.to_string(index=False))

    print("\n" + "=" * 92)
    print("PIPELINE COMPLETE — EXPORTED ARTIFACTS:")
    for p in sorted(OUTPUTS_DIR.glob("*.csv")):
        print(f"  [CSV]  {p}")
    for p in sorted(PLOTS_DIR.glob("*.png")):
        print(f"  [PLOT] {p}")
    print("=" * 92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end LGD benchmarking pipeline.")
    parser.add_argument(
        "--skip-shap",
        action="store_true",
        help="Skip SHAP beeswarm plots for faster execution.",
    )
    args = parser.parse_args()
    run_pipeline(skip_shap=args.skip_shap)


if __name__ == "__main__":
    main()
