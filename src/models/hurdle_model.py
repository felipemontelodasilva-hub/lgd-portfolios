"""Two-Stage Hurdle LGD model: Stage 1 P(cure) + Stage 2 E[LGD | cure=0]."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src.config import PortfolioSpec, RANDOM_SEED
from src.data_loader import build_preprocessor


class TwoStageHurdleLGD:
    """Classic Basel IRB Two-Stage Hurdle model for zero-inflated LGD.

    Stage 1 estimates the cure / full-recovery probability:
        p_cure(X) = P(LGD = 0 | X)
    Stage 2 estimates conditional loss severity on non-cured exposures (LGD > 0):
        mu_pos(X) = E[LGD | LGD > 0, X]
    Combined expected LGD:
        E[LGD | X] = (1 - p_cure(X)) * mu_pos(X)
    """

    name = "TwoStageHurdle"

    def __init__(
        self,
        spec: PortfolioSpec,
        stage1_c: float = 1.0,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.spec = spec
        self.stage1_c = stage1_c
        self.seed = seed
        self.preprocessor = build_preprocessor(spec, drop_first=True, scale_numeric=True)
        self.stage1_model = LogisticRegression(
            max_iter=1000,
            random_state=seed,
        )
        self.stage2_params_: Optional[np.ndarray] = None
        self.feature_names_: list[str] = []

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray | pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "TwoStageHurdleLGD":
        y_arr = np.clip(np.asarray(y, dtype=float), 0.0, 1.0)
        w_arr = None if sample_weight is None else np.asarray(sample_weight, dtype=float)

        X_tr = self.preprocessor.fit_transform(X)
        self.feature_names_ = list(self.preprocessor.get_feature_names_out())

        # Stage 1: Cure classifier (y == 0)
        is_cure = (y_arr <= 1e-12).astype(int)
        self.stage1_model.fit(X_tr, is_cure, sample_weight=w_arr)

        # Stage 2: Conditional severity via Quasi-Binomial Fractional Logit on y > 0
        pos_mask = is_cure == 0
        X_pos = sm.add_constant(X_tr[pos_mask], has_constant="add")
        y_pos = y_arr[pos_mask]
        glm_kwargs = {
            "family": sm.families.Binomial(link=sm.families.links.Logit()),
        }
        if w_arr is not None:
            glm_kwargs["var_weights"] = w_arr[pos_mask]

        glm = sm.GLM(y_pos, X_pos, **glm_kwargs)
        try:
            res = glm.fit(cov_type="HC3", maxiter=100)
            params = np.asarray(res.params, dtype=float)
            if not np.all(np.isfinite(params)):
                raise RuntimeError("Non-finite Stage 2 GLM parameters.")
            self.stage2_params_ = params
        except Exception:
            res = glm.fit_regularized(alpha=1e-4, L1_wt=0.0, maxiter=200)
            self.stage2_params_ = np.asarray(res.params, dtype=float)

        return self

    def predict_components(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Return Stage 1 cure probabilities, Stage 2 severities, and combined LGD."""
        if self.stage2_params_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        X_tr = self.preprocessor.transform(X)
        p_cure = self.stage1_model.predict_proba(X_tr)[:, 1]

        X_glm = sm.add_constant(X_tr, has_constant="add")
        sev_pos = np.clip(expit(X_glm @ self.stage2_params_), 0.0, 1.0)
        lgd_pred = np.clip((1.0 - p_cure) * sev_pos, 0.0, 1.0)
        return {
            "p_cure": p_cure,
            "severity_given_non_cure": sev_pos,
            "lgd_pred": lgd_pred,
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_components(X)["lgd_pred"]
