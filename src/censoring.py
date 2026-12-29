"""Right-censoring analysis: Naive exclusion vs. Mature-only vs. IPCW survival weighting."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from src.config import CENSOR_WINDOW_START, PortfolioSpec, RANDOM_SEED
from src.models.gbdt_models import LightGBMLGD
from src.models.hurdle_model import TwoStageHurdleLGD


def compute_ipcw_weights(
    full_df: pd.DataFrame,
    g_min: float = 0.15,
) -> pd.Series:
    """Estimate Inverse Probability of Censoring Weights (IPCW) via Kaplan-Meier.

    Censoring occurs in the recent 12-month window (`default_date >= 2025-01-01`),
    where slower non-cure workouts extend past the 2025-12-31 cutoff while rapid
    cures resolve quickly. Mature pre-2025 defaults have G(t) = 1.0 (weight 1.0).
    Within the censoring window, a Kaplan-Meier censoring survival estimator
    G_recent(t) = P(C > t | default >= 2025-01-01) assigns resolved accounts
    weight w_i = 1 / max(G_recent(t_i), g_min), upweighting slower non-cure
    resolutions to correct resolution bias.
    """
    cutoff_recent = pd.Timestamp(CENSOR_WINDOW_START)
    recent_mask = (full_df["default_date"] >= cutoff_recent).to_numpy()
    censored_event = full_df["is_censored"].to_numpy(dtype=int)
    resolved_mask = censored_event == 0

    weights = np.zeros(len(full_df), dtype=float)
    # Mature pre-2025 defaults are fully observed (censoring probability = 0)
    weights[resolved_mask & (~recent_mask)] = 1.0

    # Fit KM censoring survival curve strictly on the censoring window
    recent_df = full_df.loc[recent_mask]
    if len(recent_df) > 0 and recent_df["is_censored"].sum() > 0:
        kmf_censor = KaplanMeierFitter()
        kmf_censor.fit(
            durations=recent_df["observed_duration_months"].to_numpy(dtype=float),
            event_observed=recent_df["is_censored"].to_numpy(dtype=int),
        )
        recent_res_mask = resolved_mask & recent_mask
        recent_durations = full_df.loc[recent_res_mask, "observed_duration_months"].to_numpy(dtype=float)
        g_vals = np.asarray([float(kmf_censor.predict(t)) for t in recent_durations], dtype=float)
        g_vals = np.clip(g_vals, g_min, 1.0)
        weights[recent_res_mask] = 1.0 / g_vals
    else:
        weights[resolved_mask & recent_mask] = 1.0

    # Normalize resolved weights to mean 1.0
    if resolved_mask.any():
        weights[resolved_mask] = weights[resolved_mask] / np.mean(weights[resolved_mask])
    return pd.Series(weights, index=full_df.index, name="ipcw_weight")


def diagnose_resolution_bias(full_df: pd.DataFrame, spec: PortfolioSpec) -> Dict[str, float]:
    """Quantify resolution bias in the censored 2025 window vs. mature pre-2025 defaults."""
    cutoff_recent = pd.Timestamp(CENSOR_WINDOW_START)
    resolved = full_df[full_df["is_censored"] == 0].copy()
    resolved["ipcw_weight"] = compute_ipcw_weights(full_df).loc[resolved.index]

    mature = resolved[resolved["default_date"] < cutoff_recent]
    recent = resolved[resolved["default_date"] >= cutoff_recent]

    y_col = spec.target_col
    ipcw_recent_lgd = float(
        np.average(recent[y_col], weights=recent["ipcw_weight"])
        if len(recent) > 0
        else np.nan
    )
    return {
        "portfolio": spec.name,
        "total_accounts": int(len(full_df)),
        "censored_count": int(full_df["is_censored"].sum()),
        "censored_pct": round(float(full_df["is_censored"].mean() * 100.0), 2),
        "mature_mean_lgd": round(float(mature[y_col].mean()), 4),
        "recent_2025_resolved_lgd": round(float(recent[y_col].mean()), 4),
        "recent_2025_ipcw_lgd": round(ipcw_recent_lgd, 4),
        "mature_cure_pct": round(float(mature["is_cure"].mean() * 100.0), 2),
        "recent_2025_resolved_cure_pct": round(float(recent["is_cure"].mean() * 100.0), 2),
    }


def compare_censoring_strategies(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    spec: PortfolioSpec,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Compare Naive Exclusion, Mature-Only, and IPCW-Weighted LGD training.

    Evaluates all three censoring strategies on the mature (fully resolved,
    pre-2025) portion of the test set to measure unbiased out-of-sample error
    and mean bias, and also reports mean predicted LGD on still-open censored rows.
    """
    cutoff_recent = pd.Timestamp(CENSOR_WINDOW_START)
    weights_all = compute_ipcw_weights(full_df)
    weight_map = pd.Series(weights_all.to_numpy(), index=full_df[spec.id_col]).to_dict()
    train_weights = train_df[spec.id_col].map(weight_map).to_numpy(dtype=float)

    mature_train = train_df[train_df["default_date"] < cutoff_recent].reset_index(drop=True)
    mature_test = test_df[test_df["default_date"] < cutoff_recent].reset_index(drop=True)
    censored_df = full_df[full_df["is_censored"] == 1].reset_index(drop=True)

    y_test = mature_test[spec.target_col].to_numpy(dtype=float)
    ead_test = mature_test[spec.ead_col].to_numpy(dtype=float)

    model_factories = [
        ("TwoStageHurdle", lambda: TwoStageHurdleLGD(spec=spec, seed=seed)),
        ("LightGBM", lambda: LightGBMLGD(spec=spec, seed=seed)),
    ]

    records: List[Dict[str, object]] = []
    for model_name, factory in model_factories:
        strategies: List[Tuple[str, pd.DataFrame, np.ndarray | None]] = [
            ("Naive_Exclusion", train_df, None),
            ("Mature_Only_Pre2025", mature_train, None),
            ("IPCW_Weighted", train_df, train_weights),
        ]
        for strat_name, tr_df, sw in strategies:
            model = factory()
            model.fit(tr_df[spec.all_features], tr_df[spec.target_col], sample_weight=sw)
            pred_test = model.predict(mature_test[spec.all_features])
            pred_censored = (
                float(np.mean(model.predict(censored_df[spec.all_features])))
                if len(censored_df) > 0
                else np.nan
            )

            rmse = float(np.sqrt(np.mean((y_test - pred_test) ** 2)))
            mae = float(np.mean(np.abs(y_test - pred_test)))
            bias = float(np.mean(pred_test - y_test))
            ead_bias = float(np.sum(ead_test * (pred_test - y_test)) / np.sum(ead_test))

            records.append(
                {
                    "portfolio": spec.name,
                    "model": model_name,
                    "strategy": strat_name,
                    "train_rows": int(len(tr_df)),
                    "mature_test_rmse": round(rmse, 4),
                    "mature_test_mae": round(mae, 4),
                    "mature_test_bias": round(bias, 4),
                    "mature_ead_bias": round(ead_bias, 4),
                    "open_censored_pred_lgd": round(pred_censored, 4),
                }
            )

    return pd.DataFrame(records)


def plot_censoring_diagnostics(
    portfolio_dfs: Dict[str, Tuple[pd.DataFrame, PortfolioSpec]],
    bias_df: pd.DataFrame,
    save_path: Path,
) -> None:
    """Plot Kaplan-Meier workout survival curves and 2025 resolution bias comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = {
        "retail_mortgages": "#1f77b4",
        "unsecured_loans": "#d62728",
        "portfolio_corporate": "#2ca02c",
    }

    # Panel 1: Kaplan-Meier probability of remaining in workout P(W > t)
    ax = axes[0]
    for name, (df, spec) in portfolio_dfs.items():
        kmf = KaplanMeierFitter()
        kmf.fit(
            durations=df["observed_duration_months"],
            event_observed=1 - df["is_censored"],
            label=spec.display_name,
        )
        kmf.plot_survival_function(ax=ax, ci_show=False, linewidth=2.2, color=colors.get(name))

    ax.set_title("Kaplan-Meier Workout Survival Curve P(Unresolved > t)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Months Since Default")
    ax.set_ylabel("Probability Still in Workout")
    ax.set_xlim(0, 36)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(frameon=True)

    # Panel 2: Resolution bias in 2025 cohort (Mature vs Naive 2025 vs IPCW 2025)
    ax2 = axes[1]
    x = np.arange(len(bias_df))
    width = 0.26
    labels = [
        portfolio_dfs[p][1].display_name for p in bias_df["portfolio"]
    ]
    ax2.bar(x - width, bias_df["mature_mean_lgd"], width, label="Mature (<2025) Actual", color="#2b5c8f")
    ax2.bar(x, bias_df["recent_2025_resolved_lgd"], width, label="2025 Resolved (Biased)", color="#e07b39")
    ax2.bar(x + width, bias_df["recent_2025_ipcw_lgd"], width, label="2025 IPCW-Adjusted", color="#3a9d5d")

    for i, row in bias_df.iterrows():
        ax2.text(i - width, row["mature_mean_lgd"] + 0.015, f"{row['mature_mean_lgd']:.2f}", ha="center", fontsize=8)
        ax2.text(i, row["recent_2025_resolved_lgd"] + 0.015, f"{row['recent_2025_resolved_lgd']:.2f}", ha="center", fontsize=8)
        ax2.text(i + width, row["recent_2025_ipcw_lgd"] + 0.015, f"{row['recent_2025_ipcw_lgd']:.2f}", ha="center", fontsize=8)

    ax2.set_title("Right-Censoring Resolution Bias (2025 Cohort)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Mean Realized LGD")
    ax2.set_ylim(0, 1.05)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
