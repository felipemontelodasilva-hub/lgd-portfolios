"""LGD evaluation metrics, Normal vs. Downturn calibration, cohort checks, and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import PortfolioSpec


def compute_lgd_metrics(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    spec: PortfolioSpec,
    model_name: str,
) -> Dict[str, object]:
    """Compute account-level, EAD-weighted, and monthly-cohort LGD evaluation metrics."""
    y_true = test_df[spec.target_col].to_numpy(dtype=float)
    ead = test_df[spec.ead_col].to_numpy(dtype=float)
    pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)

    rmse = float(np.sqrt(mean_squared_error(y_true, pred)))
    mae = float(mean_absolute_error(y_true, pred))
    r2 = float(r2_score(y_true, pred))
    spearman_val = float(spearmanr(y_true, pred).statistic)

    ead_sum = float(np.sum(ead))
    ead_rmse = float(np.sqrt(np.sum(ead * ((y_true - pred) ** 2)) / ead_sum))
    ead_bias = float(np.sum(ead * (pred - y_true)) / ead_sum)

    mean_actual = float(np.mean(y_true))
    mean_pred = float(np.mean(pred))
    mean_bias = mean_pred - mean_actual
    cal_ratio = mean_pred / mean_actual if mean_actual > 0 else np.nan

    # Monthly cohort correlation check (tracks macro-cycle alignment)
    cohort_df = pd.DataFrame(
        {
            "default_month": test_df["default_month"].to_numpy(),
            "actual": y_true,
            "pred": pred,
            "macro": test_df[spec.primary_macro_col].to_numpy(dtype=float),
        }
    )
    monthly = cohort_df.groupby("default_month").mean()
    cohort_pred_corr = float(monthly["actual"].corr(monthly["pred"]))
    cohort_macro_corr = float(monthly["actual"].corr(monthly["macro"]))

    return {
        "portfolio": spec.name,
        "model": model_name,
        "test_rows": int(len(y_true)),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "ead_weighted_rmse": round(ead_rmse, 4),
        "spearman_r": round(spearman_val, 4),
        "mean_actual_lgd": round(mean_actual, 4),
        "mean_pred_lgd": round(mean_pred, 4),
        "mean_bias": round(mean_bias, 4),
        "ead_weighted_bias": round(ead_bias, 4),
        "calibration_ratio": round(cal_ratio, 4),
        "monthly_cohort_corr": round(cohort_pred_corr, 4),
        "cohort_macro_corr": round(cohort_macro_corr, 4),
    }


def compute_downturn_calibration(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    spec: PortfolioSpec,
    model_name: str,
) -> Dict[str, object]:
    """Evaluate Normal vs. Downturn LGD bias and downturn lift capture."""
    y_true = test_df[spec.target_col].to_numpy(dtype=float)
    pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    is_dt = test_df["is_downturn"].to_numpy(dtype=int) == 1
    is_norm = ~is_dt

    norm_act = float(np.mean(y_true[is_norm]))
    norm_pred = float(np.mean(pred[is_norm]))
    dt_act = float(np.mean(y_true[is_dt]))
    dt_pred = float(np.mean(pred[is_dt]))

    act_lift = dt_act - norm_act
    pred_lift = dt_pred - norm_pred
    lift_capture = (pred_lift / act_lift * 100.0) if abs(act_lift) > 1e-6 else np.nan

    return {
        "portfolio": spec.name,
        "model": model_name,
        "normal_rows": int(is_norm.sum()),
        "downturn_rows": int(is_dt.sum()),
        "normal_actual_lgd": round(norm_act, 4),
        "normal_pred_lgd": round(norm_pred, 4),
        "normal_bias": round(norm_pred - norm_act, 4),
        "downturn_actual_lgd": round(dt_act, 4),
        "downturn_pred_lgd": round(dt_pred, 4),
        "downturn_bias": round(dt_pred - dt_act, 4),
        "actual_downturn_lift": round(act_lift, 4),
        "pred_downturn_lift": round(pred_lift, 4),
        "lift_capture_pct": round(float(lift_capture), 1),
    }


def plot_lgd_distributions(
    portfolio_dfs: Dict[str, Tuple[pd.DataFrame, PortfolioSpec]],
    save_path: Path,
) -> None:
    """Plot realized LGD histograms highlighting bimodal spikes at 0 and 1."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    palette = ["#1f77b4", "#d62728", "#2ca02c"]

    for ax, (name, (df, spec)), color in zip(axes, portfolio_dfs.items(), palette):
        resolved = df[df["is_censored"] == 0]
        lgd = resolved[spec.target_col].to_numpy(dtype=float)
        p0 = float((lgd == 0.0).mean() * 100.0)
        p1 = float((lgd == 1.0).mean() * 100.0)

        ax.hist(lgd, bins=25, range=(0, 1), color=color, alpha=0.80, edgecolor="white")
        ax.axvline(np.mean(lgd), color="black", linestyle="--", linewidth=1.6, label=f"Mean = {np.mean(lgd):.3f}")
        ax.axvline(np.median(lgd), color="#ff7f0e", linestyle=":", linewidth=1.8, label=f"Median = {np.median(lgd):.3f}")
        ax.set_title(f"{spec.display_name}\n(Exact 0: {p0:.1f}% | Exact 1: {p1:.1f}%)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Realized LGD")
        ax.set_ylabel("Count of Resolved Accounts")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5, frameon=True)

    plt.suptitle("Realized LGD Distributions Across Portfolios (Bimodal / Zero-One-Inflated)", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_curves(
    predictions_by_portfolio: Dict[str, Tuple[PortfolioSpec, np.ndarray, Dict[str, np.ndarray]]],
    save_path: Path,
    n_bins: int = 10,
) -> None:
    """Plot decile calibration curves comparing all LGD models against the ideal 45-degree line."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    model_styles = {
        "FractionalLogit": ("#7f7f7f", "--", "o"),
        "TwoStageHurdle": ("#1f77b4", "-", "s"),
        "ZOIB": ("#9467bd", "-", "^"),
        "LightGBM": ("#2ca02c", "-", "D"),
        "XGBoost": ("#ff7f0e", "-.", "v"),
        "TwoStageGBDT": ("#d62728", "-", "P"),
    }

    for ax, (name, (spec, y_true, model_preds)) in zip(axes, predictions_by_portfolio.items()):
        ax.plot([0, 1], [0, 1], "k:", linewidth=1.4, label="Perfect Calibration")
        for model_name, y_pred in model_preds.items():
            df_cal = pd.DataFrame({"actual": y_true, "pred": y_pred})
            df_cal["bin"] = pd.qcut(df_cal["pred"], q=n_bins, duplicates="drop")
            grouped = df_cal.groupby("bin", observed=True).mean()
            color, ls, marker = model_styles.get(model_name, ("#333333", "-", "o"))
            ax.plot(
                grouped["pred"],
                grouped["actual"],
                linestyle=ls,
                marker=marker,
                markersize=4.5,
                linewidth=1.7,
                color=color,
                label=model_name,
            )

        ax.set_title(spec.display_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean Predicted LGD (Decile Bin)")
        ax.set_ylabel("Mean Realized LGD")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left", frameon=True)

    plt.suptitle("Decile Calibration Curves Across LGD Models (Out-of-Sample Test Sets)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_downturn_calibration(
    downturn_df: pd.DataFrame,
    portfolio_specs: Dict[str, PortfolioSpec],
    save_path: Path,
) -> None:
    """Plot Actual vs. Predicted Normal and Downturn LGD across models and portfolios."""
    portfolios = list(portfolio_specs.keys())
    fig, axes = plt.subplots(1, len(portfolios), figsize=(17, 5.2))

    for ax, pname in zip(axes, portfolios):
        sub = downturn_df[downturn_df["portfolio"] == pname].reset_index(drop=True)
        x = np.arange(len(sub))
        w = 0.35

        ax.bar(x - w / 2, sub["normal_pred_lgd"], w, label="Pred Normal LGD", color="#4c78a8", alpha=0.88)
        ax.bar(x + w / 2, sub["downturn_pred_lgd"], w, label="Pred Downturn LGD", color="#e45756", alpha=0.88)

        norm_act = float(sub["normal_actual_lgd"].iloc[0])
        dt_act = float(sub["downturn_actual_lgd"].iloc[0])
        ax.axhline(norm_act, color="#1f3b5c", linestyle="--", linewidth=1.6, label=f"Actual Normal ({norm_act:.3f})")
        ax.axhline(dt_act, color="#8c1d18", linestyle="--", linewidth=1.6, label=f"Actual Downturn ({dt_act:.3f})")

        ax.set_title(portfolio_specs[pname].display_name, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["model"], rotation=28, ha="right", fontsize=8.5)
        ax.set_ylabel("Mean LGD")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    plt.suptitle("Normal vs. Downturn LGD Calibration Across Models", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shap_summary(
    lgb_model,
    X_test: pd.DataFrame,
    spec: PortfolioSpec,
    save_path: Path,
    max_samples: int = 1200,
    seed: int = 42,
) -> None:
    """Compute SHAP values via TreeExplainer on LightGBMLGD and save summary beeswarm plot."""
    X_tr = lgb_model.transform_features(X_test)
    if len(X_tr) > max_samples:
        X_sample = X_tr.sample(n=max_samples, random_state=seed)
    else:
        X_sample = X_tr

    explainer = shap.TreeExplainer(lgb_model.model)
    shap_values = explainer.shap_values(X_sample)

    plt.figure(figsize=(9.5, 6.0))
    shap.summary_plot(
        shap_values,
        X_sample,
        max_display=12,
        show=False,
        plot_size=(9.5, 6.0),
    )
    plt.title(f"SHAP Feature Impact on Predicted LGD — {spec.display_name} (LightGBM)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")
