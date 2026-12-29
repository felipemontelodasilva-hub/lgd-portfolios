"""Corporate-specific LGD extras: Obligor GroupKFold leakage audit & market_lgd calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from src.config import N_SPLITS_CV, PortfolioSpec, RANDOM_SEED
from src.models.fractional_logit import FractionalLogitLGD
from src.models.gbdt_models import LightGBMLGD, XGBoostLGD
from src.models.hurdle_model import TwoStageHurdleLGD
from src.models.zoib_model import ZOIBModelLGD


def run_obligor_group_kfold(
    corp_df: pd.DataFrame,
    spec: PortfolioSpec,
    n_splits: int = N_SPLITS_CV,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Compare Naive KFold vs. Obligor StratifiedGroupKFold on Corporate LGD.

    Because multiple corporate facilities can belong to the same defaulted
    `obligor_id` (sharing fundamentals and latent distress shocks), naive KFold
    leaks obligor information across folds and produces overly optimistic error
    estimates. StratifiedGroupKFold prevents obligor leakage.
    """
    resolved = corp_df[corp_df["is_censored"] == 0].reset_index(drop=True)
    X = resolved[spec.all_features]
    y = resolved[spec.target_col].to_numpy(dtype=float)
    ead = resolved[spec.ead_col].to_numpy(dtype=float)
    groups = resolved["obligor_id"].to_numpy()
    downturn = resolved["is_downturn"].to_numpy(dtype=int)

    naive_kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    group_kf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    model_builders = [
        ("FractionalLogit", lambda: FractionalLogitLGD(spec=spec)),
        ("TwoStageHurdle", lambda: TwoStageHurdleLGD(spec=spec, seed=seed)),
        ("ZOIB", lambda: ZOIBModelLGD(spec=spec, seed=seed)),
        ("LightGBM", lambda: LightGBMLGD(spec=spec, seed=seed)),
        ("XGBoost", lambda: XGBoostLGD(spec=spec, seed=seed)),
    ]

    rows: List[Dict[str, object]] = []
    for model_name, builder in model_builders:
        for scheme_name, splitter in [
            ("Obligor_StratifiedGroupKFold", group_kf.split(X, downturn, groups=groups)),
            ("Naive_KFold", naive_kf.split(X)),
        ]:
            oof_pred = np.zeros(len(resolved), dtype=float)
            for tr_idx, va_idx in splitter:
                m = builder()
                m.fit(X.iloc[tr_idx], y[tr_idx])
                oof_pred[va_idx] = m.predict(X.iloc[va_idx])

            rmse = float(np.sqrt(mean_squared_error(y, oof_pred)))
            mae = float(mean_absolute_error(y, oof_pred))
            r2 = float(r2_score(y, oof_pred))
            ead_rmse = float(np.sqrt(np.sum(ead * ((y - oof_pred) ** 2)) / np.sum(ead)))

            rows.append(
                {
                    "model": model_name,
                    "cv_scheme": scheme_name,
                    "oof_rmse": round(rmse, 4),
                    "oof_mae": round(mae, 4),
                    "oof_r2": round(r2, 4),
                    "oof_ead_rmse": round(ead_rmse, 4),
                }
            )

    return pd.DataFrame(rows)


def run_market_lgd_calibration(
    corp_df: pd.DataFrame,
    save_plot_path: Path | None = None,
    n_splits: int = N_SPLITS_CV,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Calibrate 30-day post-default `market_lgd` to ultimate discounted `workout_lgd`.

    Market trading prices 30 days after default typically incorporate a distressed
    liquidity risk premium (higher in downturns). This function quantifies the raw
    spread and fits an obligor-grouped cross-validated Quasi-Binomial calibration
    mapping `market_lgd` + seniority + macro regime -> `workout_lgd`.
    """
    quoted = corp_df[
        (corp_df["is_censored"] == 0) & corp_df["market_lgd"].notna()
    ].reset_index(drop=True)

    y_workout = quoted["workout_lgd"].to_numpy(dtype=float)
    y_market = quoted["market_lgd"].to_numpy(dtype=float)
    is_dt = quoted["is_downturn"].to_numpy(dtype=int)
    groups = quoted["obligor_id"].to_numpy()

    # Raw 30-day market LGD spread statistics
    spread = y_market - y_workout
    spread_stats = {
        "quoted_resolved_rows": int(len(quoted)),
        "corr_market_workout": round(float(np.corrcoef(y_market, y_workout)[0, 1]), 4),
        "raw_market_rmse": round(float(np.sqrt(mean_squared_error(y_workout, y_market))), 4),
        "raw_market_mae": round(float(mean_absolute_error(y_workout, y_market)), 4),
        "raw_market_bias_all": round(float(np.mean(spread)), 4),
        "raw_market_spread_normal": round(float(np.mean(spread[is_dt == 0])), 4),
        "raw_market_spread_downturn": round(float(np.mean(spread[is_dt == 1])), 4),
    }

    # Obligor-grouped CV calibration: map market_lgd + seniority + macro -> workout_lgd
    num_cols = ["market_lgd", "macro_default_rate_at_default", "is_downturn"]
    cat_cols = ["seniority", "facility_type"]

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_cal = np.zeros(len(quoted), dtype=float)

    for tr_idx, va_idx in sgkf.split(quoted, is_dt, groups=groups):
        pre = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
            ]
        )
        X_tr = sm.add_constant(pre.fit_transform(quoted.iloc[tr_idx]), has_constant="add")
        X_va = sm.add_constant(pre.transform(quoted.iloc[va_idx]), has_constant="add")

        glm = sm.GLM(
            y_workout[tr_idx],
            X_tr,
            family=sm.families.Binomial(link=sm.families.links.Logit()),
        )
        res = glm.fit(maxiter=100)
        oof_cal[va_idx] = np.clip(expit(X_va @ np.asarray(res.params, dtype=float)), 0.0, 1.0)

    cal_spread = oof_cal - y_workout
    spread_stats.update(
        {
            "calibrated_rmse": round(float(np.sqrt(mean_squared_error(y_workout, oof_cal))), 4),
            "calibrated_mae": round(float(mean_absolute_error(y_workout, oof_cal)), 4),
            "calibrated_r2": round(float(r2_score(y_workout, oof_cal)), 4),
            "calibrated_bias_all": round(float(np.mean(cal_spread)), 4),
            "calibrated_bias_normal": round(float(np.mean(cal_spread[is_dt == 0])), 4),
            "calibrated_bias_downturn": round(float(np.mean(cal_spread[is_dt == 1])), 4),
        }
    )

    summary_df = pd.DataFrame(
        [
            {
                "method": "Raw_30d_Market_LGD",
                "rmse": spread_stats["raw_market_rmse"],
                "mae": spread_stats["raw_market_mae"],
                "bias_all": spread_stats["raw_market_bias_all"],
                "bias_normal": spread_stats["raw_market_spread_normal"],
                "bias_downturn": spread_stats["raw_market_spread_downturn"],
            },
            {
                "method": "Calibrated_Market_to_Workout_GLM",
                "rmse": spread_stats["calibrated_rmse"],
                "mae": spread_stats["calibrated_mae"],
                "bias_all": spread_stats["calibrated_bias_all"],
                "bias_normal": spread_stats["calibrated_bias_normal"],
                "bias_downturn": spread_stats["calibrated_bias_downturn"],
            },
        ]
    )

    if save_plot_path is not None:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

        for ax, x_vals, title, xlabel in [
            (
                axes[0],
                y_market,
                f"Raw 30-Day Market LGD vs. Workout LGD\n(RMSE={spread_stats['raw_market_rmse']:.3f}, Downturn Spread={spread_stats['raw_market_spread_downturn']:+.3f})",
                "Raw 30-Day Market LGD",
            ),
            (
                axes[1],
                oof_cal,
                f"Calibrated Market->Workout LGD (Obligor GroupKFold)\n(RMSE={spread_stats['calibrated_rmse']:.3f}, Downturn Bias={spread_stats['calibrated_bias_downturn']:+.3f})",
                "Calibrated Predicted Workout LGD",
            ),
        ]:
            ax.scatter(
                x_vals[is_dt == 0],
                y_workout[is_dt == 0],
                alpha=0.45,
                s=22,
                color="#1f77b4",
                label="Normal Regime",
            )
            ax.scatter(
                x_vals[is_dt == 1],
                y_workout[is_dt == 1],
                alpha=0.55,
                s=24,
                color="#d62728",
                label="Downturn Regime",
            )
            ax.plot([0, 1], [0, 1], "k--", linewidth=1.4, label="45° Ideal")
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Realized Discounted Workout LGD")
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8.5, frameon=True)

        plt.tight_layout()
        save_plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return summary_df, spread_stats
