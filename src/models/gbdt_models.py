"""Gradient Boosted Decision Tree LGD models: LightGBM, XGBoost, and Two-Stage GBDT."""

from __future__ import annotations

from typing import Dict, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import PortfolioSpec, RANDOM_SEED
from src.data_loader import build_preprocessor


class _BaseGBDTLGD:
    """Shared preprocessing wrapper for tree-based LGD estimators."""

    def __init__(self, spec: PortfolioSpec, seed: int = RANDOM_SEED) -> None:
        self.spec = spec
        self.seed = seed
        # Trees do not require scaling or reference-level dropping
        self.preprocessor = build_preprocessor(spec, drop_first=False, scale_numeric=False)
        self.feature_names_: list[str] = []

    def _transform_df(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        if fit:
            arr = self.preprocessor.fit_transform(X)
            self.feature_names_ = list(self.preprocessor.get_feature_names_out())
        else:
            arr = self.preprocessor.transform(X)
        return pd.DataFrame(arr, columns=self.feature_names_, index=X.index)


class LightGBMLGD(_BaseGBDTLGD):
    """Single-stage LightGBM Regressor using cross-entropy loss for [0, 1] LGD."""

    name = "LightGBM"

    def __init__(
        self,
        spec: PortfolioSpec,
        n_estimators: int = 350,
        learning_rate: float = 0.04,
        num_leaves: int = 31,
        min_child_samples: int = 30,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        seed: int = RANDOM_SEED,
    ) -> None:
        super().__init__(spec=spec, seed=seed)
        self.model = lgb.LGBMRegressor(
            objective="xentropy",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=subsample,
            subsample_freq=1,
            colsample_bytree=colsample_bytree,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray | pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "LightGBMLGD":
        X_tr = self._transform_df(X, fit=True)
        y_arr = np.clip(np.asarray(y, dtype=float), 0.0, 1.0)
        self.model.fit(X_tr, y_arr, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_tr = self._transform_df(X, fit=False)
        return np.clip(self.model.predict(X_tr), 0.0, 1.0)

    def transform_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return transformed feature matrix aligned with tree splits (for SHAP)."""
        return self._transform_df(X, fit=False)


class XGBoostLGD(_BaseGBDTLGD):
    """Single-stage XGBoost Regressor using native `reg:logistic` loss for [0, 1] LGD."""

    name = "XGBoost"

    def __init__(
        self,
        spec: PortfolioSpec,
        n_estimators: int = 350,
        learning_rate: float = 0.04,
        max_depth: int = 5,
        min_child_weight: float = 10.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        seed: int = RANDOM_SEED,
    ) -> None:
        super().__init__(spec=spec, seed=seed)
        self.model = xgb.XGBRegressor(
            objective="reg:logistic",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_child_weight=min_child_weight,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=0.1,
            reg_lambda=1.5,
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray | pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "XGBoostLGD":
        X_tr = self._transform_df(X, fit=True)
        y_arr = np.clip(np.asarray(y, dtype=float), 0.0, 1.0)
        self.model.fit(X_tr, y_arr, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_tr = self._transform_df(X, fit=False)
        return np.clip(self.model.predict(X_tr), 0.0, 1.0)


class TwoStageGBDTLGD(_BaseGBDTLGD):
    """Two-Stage Hurdle GBDT: LightGBM Cure Classifier + LightGBM Severity Regressor."""

    name = "TwoStageGBDT"

    def __init__(
        self,
        spec: PortfolioSpec,
        n_estimators: int = 300,
        learning_rate: float = 0.04,
        num_leaves: int = 24,
        min_child_samples: int = 30,
        seed: int = RANDOM_SEED,
    ) -> None:
        super().__init__(spec=spec, seed=seed)
        self.stage1_clf = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        self.stage2_reg = lgb.LGBMRegressor(
            objective="xentropy",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed + 1,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray | pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "TwoStageGBDTLGD":
        X_tr = self._transform_df(X, fit=True)
        y_arr = np.clip(np.asarray(y, dtype=float), 0.0, 1.0)
        w_arr = None if sample_weight is None else np.asarray(sample_weight, dtype=float)

        is_cure = (y_arr <= 1e-12).astype(int)
        self.stage1_clf.fit(X_tr, is_cure, sample_weight=w_arr)

        pos_mask = is_cure == 0
        w_pos = None if w_arr is None else w_arr[pos_mask]
        self.stage2_reg.fit(X_tr.iloc[pos_mask], y_arr[pos_mask], sample_weight=w_pos)
        return self

    def predict_components(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        X_tr = self._transform_df(X, fit=False)
        p_cure = self.stage1_clf.predict_proba(X_tr)[:, 1]
        sev_pos = np.clip(self.stage2_reg.predict(X_tr), 0.0, 1.0)
        lgd_pred = np.clip((1.0 - p_cure) * sev_pos, 0.0, 1.0)
        return {
            "p_cure": p_cure,
            "severity_given_non_cure": sev_pos,
            "lgd_pred": lgd_pred,
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_components(X)["lgd_pred"]
