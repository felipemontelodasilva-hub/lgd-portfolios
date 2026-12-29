"""Fractional Logit (Papke-Wooldridge Quasi-Binomial GLM) baseline for LGD."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit

from src.config import PortfolioSpec
from src.data_loader import build_preprocessor


class FractionalLogitLGD:
    """Quasi-binomial GLM with logit link for bounded [0, 1] LGD outcomes.

    Implements Papke & Wooldridge (1996) fractional response regression via
    `statsmodels.api.GLM` with Binomial family, Logit link, and HC3 robust
    covariance estimation.
    """

    name = "FractionalLogit"

    def __init__(self, spec: PortfolioSpec, l2_alpha: float = 1e-4) -> None:
        self.spec = spec
        self.l2_alpha = l2_alpha
        self.preprocessor = build_preprocessor(spec, drop_first=True, scale_numeric=True)
        self.feature_names_: list[str] = []
        self.result_ = None
        self.params_: Optional[np.ndarray] = None

    def _design_matrix(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        if fit:
            X_tr = self.preprocessor.fit_transform(X)
            self.feature_names_ = ["const"] + list(self.preprocessor.get_feature_names_out())
        else:
            X_tr = self.preprocessor.transform(X)
        return sm.add_constant(X_tr, has_constant="add")

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray | pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "FractionalLogitLGD":
        y_arr = np.clip(np.asarray(y, dtype=float), 0.0, 1.0)
        X_mat = self._design_matrix(X, fit=True)

        glm_kwargs = {
            "family": sm.families.Binomial(link=sm.families.links.Logit()),
        }
        if sample_weight is not None:
            glm_kwargs["var_weights"] = np.asarray(sample_weight, dtype=float)

        model = sm.GLM(y_arr, X_mat, **glm_kwargs)
        try:
            self.result_ = model.fit(cov_type="HC3", maxiter=100)
            self.params_ = np.asarray(self.result_.params, dtype=float)
            if not np.all(np.isfinite(self.params_)):
                raise RuntimeError("Non-finite GLM parameters encountered.")
        except Exception:
            # Fallback to mildly L2-regularized fit if collinearity occurs
            self.result_ = model.fit_regularized(alpha=self.l2_alpha, L1_wt=0.0, maxiter=200)
            self.params_ = np.asarray(self.result_.params, dtype=float)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.params_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        X_mat = self._design_matrix(X, fit=False)
        return np.clip(expit(X_mat @ self.params_), 0.0, 1.0)

    def summary_table(self) -> pd.DataFrame:
        """Return coefficient table with standard errors and p-values when available."""
        if self.result_ is None:
            raise RuntimeError("Model is not fitted.")
        df = pd.DataFrame({"feature": self.feature_names_, "coef": self.params_})
        if hasattr(self.result_, "bse") and self.result_.bse is not None:
            df["std_err"] = np.asarray(self.result_.bse, dtype=float)
            df["p_value"] = np.asarray(self.result_.pvalues, dtype=float)
        return df
