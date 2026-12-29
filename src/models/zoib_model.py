"""Zero-and-One-Inflated Beta (ZOIB) regression model for bimodal [0, 1] LGD."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln
from sklearn.linear_model import LogisticRegression

from src.config import PortfolioSpec, RANDOM_SEED
from src.data_loader import build_preprocessor


class ZOIBModelLGD:
    """Zero-and-One-Inflated Beta (ZOIB) regression via exact MLE.

    Models LGD on [0, 1] as a three-part probability mixture (Ospina & Ferrari, 2012):
      1. Point mass at 0:  p0(X) = P(Y = 0 | X)
      2. Point mass at 1:  p1(X) = (1 - p0(X)) * P(Y = 1 | Y > 0, X)
      3. Interior (0, 1):  Y | 0 < Y < 1, X ~ Beta(mu(X) * phi, (1 - mu(X)) * phi)
         with logit link mu(X) = sigmoid(X @ beta) and precision phi = exp(log_phi).

    Combined expected value:
        E[Y | X] = p1(X) + (1 - p0(X) - p1(X)) * mu(X)
    """

    name = "ZOIB"

    def __init__(
        self,
        spec: PortfolioSpec,
        l2_beta: float = 1e-3,
        clf_c: float = 1.0,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.spec = spec
        self.l2_beta = l2_beta
        self.clf_c = clf_c
        self.seed = seed
        self.preprocessor = build_preprocessor(spec, drop_first=True, scale_numeric=True)
        self.zero_clf = LogisticRegression(max_iter=1000, random_state=seed)
        self.one_clf = LogisticRegression(max_iter=1000, random_state=seed)
        self.beta_params_: Optional[np.ndarray] = None
        self.phi_: float = 5.0
        self.has_zeros_: bool = True
        self.has_ones_: bool = True

    @staticmethod
    def _fit_beta_mle(
        X_int: np.ndarray,
        y_int: np.ndarray,
        w_int: np.ndarray,
        l2_reg: float,
    ) -> tuple[np.ndarray, float]:
        """Fit Beta regression (logit mean link, constant precision phi) via L-BFGS-B."""
        n, p = X_int.shape
        X_aug = np.column_stack([np.ones(n), X_int])
        y_c = np.clip(y_int, 1e-5, 1.0 - 1e-5)
        log_y = np.log(y_c)
        log_1my = np.log(1.0 - y_c)
        logit_y = log_y - log_1my
        w_norm = w_int / np.sum(w_int)

        # Initialize intercept at weighted empirical logit mean
        y_mean = float(np.clip(np.sum(w_norm * y_c), 0.05, 0.95))
        theta0 = np.zeros(p + 2, dtype=float)
        theta0[0] = np.log(y_mean / (1.0 - y_mean))
        theta0[-1] = np.log(5.0)  # initial log(phi)

        def neg_log_lik_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            beta = theta[:-1]
            log_phi = float(np.clip(theta[-1], -2.0, 5.5))
            phi = np.exp(log_phi)

            eta = np.clip(X_aug @ beta, -15.0, 15.0)
            mu = np.clip(expit(eta), 1e-6, 1.0 - 1e-6)
            a = mu * phi
            b = (1.0 - mu) * phi

            # Weighted negative log-likelihood
            ll = (
                gammaln(phi)
                - gammaln(a)
                - gammaln(b)
                + (a - 1.0) * log_y
                + (b - 1.0) * log_1my
            )
            penalty = 0.5 * l2_reg * float(np.sum(beta[1:] ** 2))
            nll = -float(np.sum(w_norm * ll)) + penalty

            # Analytic gradients
            psi_a = digamma(a)
            psi_b = digamma(b)
            psi_phi = digamma(phi)

            d_ll_d_eta = phi * (logit_y - (psi_a - psi_b)) * mu * (1.0 - mu)
            grad_beta = -(X_aug.T @ (w_norm * d_ll_d_eta))
            grad_beta[1:] += l2_reg * beta[1:]

            d_ll_d_log_phi = phi * (
                psi_phi - mu * psi_a - (1.0 - mu) * psi_b + mu * log_y + (1.0 - mu) * log_1my
            )
            grad_log_phi = -float(np.sum(w_norm * d_ll_d_log_phi))

            grad = np.concatenate([grad_beta, [grad_log_phi]])
            return nll, grad

        res = minimize(
            neg_log_lik_and_grad,
            theta0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 300, "ftol": 1e-10},
        )
        beta_hat = res.x[:-1]
        phi_hat = float(np.exp(np.clip(res.x[-1], -2.0, 5.5)))
        return beta_hat, phi_hat

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray | pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "ZOIBModelLGD":
        y_arr = np.clip(np.asarray(y, dtype=float), 0.0, 1.0)
        w_arr = (
            np.ones(len(y_arr), dtype=float)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=float)
        )

        X_tr = self.preprocessor.fit_transform(X)

        is_zero = (y_arr <= 1e-12).astype(int)
        is_one = (y_arr >= 1.0 - 1e-12).astype(int)

        # Component 1: P(Y = 0 | X)
        self.has_zeros_ = bool(is_zero.sum() > 0 and is_zero.sum() < len(is_zero))
        if self.has_zeros_:
            self.zero_clf.fit(X_tr, is_zero, sample_weight=w_arr)

        # Component 2: P(Y = 1 | Y > 0, X)
        pos_mask = is_zero == 0
        y_one_given_pos = is_one[pos_mask]
        self.has_ones_ = bool(
            y_one_given_pos.sum() > 0 and y_one_given_pos.sum() < len(y_one_given_pos)
        )
        if self.has_ones_:
            self.one_clf.fit(X_tr[pos_mask], y_one_given_pos, sample_weight=w_arr[pos_mask])

        # Component 3: Beta regression on strictly interior (0, 1) observations
        int_mask = (is_zero == 0) & (is_one == 0)
        self.beta_params_, self.phi_ = self._fit_beta_mle(
            X_tr[int_mask],
            y_arr[int_mask],
            w_arr[int_mask],
            l2_reg=self.l2_beta,
        )
        return self

    def predict_components(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Return mixture probabilities (p0, p1, p_int), Beta mean, and combined LGD."""
        if self.beta_params_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        X_tr = self.preprocessor.transform(X)
        n = X_tr.shape[0]

        p_zero = (
            self.zero_clf.predict_proba(X_tr)[:, 1]
            if self.has_zeros_
            else np.zeros(n, dtype=float)
        )
        p_one_cond = (
            self.one_clf.predict_proba(X_tr)[:, 1]
            if self.has_ones_
            else np.zeros(n, dtype=float)
        )
        p_one = (1.0 - p_zero) * p_one_cond
        p_int = np.clip(1.0 - p_zero - p_one, 0.0, 1.0)

        X_aug = np.column_stack([np.ones(n), X_tr])
        mu_int = expit(np.clip(X_aug @ self.beta_params_, -15.0, 15.0))

        lgd_pred = np.clip(p_one + p_int * mu_int, 0.0, 1.0)
        return {
            "p_zero": p_zero,
            "p_one": p_one,
            "p_interior": p_int,
            "mu_interior": mu_int,
            "lgd_pred": lgd_pred,
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_components(X)["lgd_pred"]
