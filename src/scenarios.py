"""
Scenario classification and contact-point root equations for the RVaR
convex-envelope problem.

Scenario 1 (simpler envelope):
    d_alpha >= d_beta  AND  k_alpha <= d_alpha

Scenario 2 (richer envelope):
    otherwise

Contact-point equations
-----------------------
Scenario 1, 0 < lambda < 1:
    f_lambda(s) = phi_lambda(s) - phi_lambda(w(alpha)) - phi_lambda'(s)*(s - w(alpha)) = 0
    solved on s in (w(beta), 1)   →  root is t0(lambda)

Scenario 1, lambda = 0:
    No interior root. Envelope is the linear chord from w(alpha) to 1.

Scenario 2, lambda = 0:
    g_0(s) = 1 - phi_0(s) - phi_0'(s)*(1 - s) = 0
    solved on s in (w(alpha), w(beta))  →  root is t0

Scenario 2, 0 < lambda < 1:
    underline_s(lambda) = w(1 - F_xi((A_lambda/lambda)*G_xi(1 - beta)))
    h_lambda(s) = phi_lambda(y(s)) - phi_lambda(s) - phi_lambda'(s)*(y(s) - s) = 0
    solved on s in (underline_s, w(beta))  →  root is t1(lambda)
    t2(lambda) = y(t1(lambda))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import brentq

from src.model import BSParams, w, w_inv, G_xi, F_xi, EPS
from src.transforms import (
    varphi_lambda,
    dvarphi_ds,
    slope_d_alpha,
    slope_d_beta,
    k_alpha_value,
    y_func,
    A_lam,
)


# ─── Scenario classification ─────────────────────────────────────────────────

SCENARIO_1 = 1
SCENARIO_2 = 2


@dataclass
class ScenarioResult:
    """Output of scenario classification."""
    scenario: int
    d_alpha: float
    d_beta: float
    k_alpha: float
    wa: float        # w(alpha)
    wb: float        # w(beta)


def classify_scenario(
    alpha: float,
    beta: float,
    lam: float,
    params: BSParams,
) -> ScenarioResult:
    """
    Classify parameter tuple (alpha, beta, lambda) into Scenario 1 or 2.

    Scenario 1: d_alpha >= d_beta  AND  k_alpha <= d_alpha
    Scenario 2: otherwise

    Parameters
    ----------
    alpha, beta : RVaR tail parameters with 0 <= alpha < beta <= 1
    lam         : lambda in [0, 1]
    params      : BSParams
    """
    wa = w(float(alpha), params) if alpha > EPS else 0.0
    wb = w(float(beta), params)

    da = slope_d_alpha(alpha, beta, lam, params)
    db = slope_d_beta(alpha, beta, lam, params)
    ka = k_alpha_value(alpha, beta, lam, params)

    if da >= db and ka <= da:
        scenario = SCENARIO_1
    else:
        scenario = SCENARIO_2

    return ScenarioResult(
        scenario=scenario,
        d_alpha=da,
        d_beta=db,
        k_alpha=ka,
        wa=wa,
        wb=wb,
    )


# ─── Contact-point root equations ────────────────────────────────────────────

def f_lambda_eq(
    s: float,
    alpha: float,
    beta: float,
    lam: float,
    params: BSParams,
) -> float:
    """
    Root equation for Scenario 1 with 0 < lambda < 1:

        f_lambda(s) = phi_lambda(s) - phi_lambda(w(alpha))
                      - phi_lambda'(s) * (s - w(alpha))

    Solved on (w(beta), 1) for t0(lambda).
    """
    wa = w(float(alpha), params) if alpha > EPS else 0.0
    phi_wa = varphi_lambda(wa, alpha, beta, lam, params)
    phi_s = varphi_lambda(s, alpha, beta, lam, params)
    dphi_s = dvarphi_ds(s, alpha, beta, lam, params)
    return phi_s - phi_wa - dphi_s * (s - wa)


def g0_eq(
    s: float,
    alpha: float,
    beta: float,
    params: BSParams,
) -> float:
    """
    Root equation for Scenario 2 with lambda = 0:

        g_0(s) = 1 - phi_0(s) - phi_0'(s) * (1 - s)

    Solved on (w(alpha), w(beta)) for t0.
    The constant 1 represents phi_lambda(1) when lambda=0: phi_0(1) = 0 + 1 = 1.
    """
    lam = 0.0
    phi_s = varphi_lambda(s, alpha, beta, lam, params)
    dphi_s = dvarphi_ds(s, alpha, beta, lam, params)
    return 1.0 - phi_s - dphi_s * (1.0 - s)


def h_lambda_eq(
    s: float,
    alpha: float,
    beta: float,
    lam: float,
    params: BSParams,
) -> float:
    """
    Root equation for Scenario 2 with 0 < lambda < 1:

        h_lambda(s) = phi_lambda(y(s)) - phi_lambda(s)
                      - phi_lambda'(s) * (y(s) - s)

    Solved on (underline_s, w(beta)) for t1(lambda).
    """
    ys = float(y_func(s, alpha, beta, lam, params))
    phi_s = varphi_lambda(s, alpha, beta, lam, params)
    phi_y = varphi_lambda(ys, alpha, beta, lam, params)
    dphi_s = dvarphi_ds(s, alpha, beta, lam, params)
    return phi_y - phi_s - dphi_s * (ys - s)


def underline_s(
    alpha: float,
    beta: float,
    lam: float,
    params: BSParams,
) -> float:
    """
    Lower bound of the search interval for t1(lambda) in Scenario 2:

        underline_s(lambda) = w(1 - F_xi((A_lambda/lambda)*G_xi(1-beta)))
    """
    Al = A_lam(lam, alpha, beta)
    xi_val = (Al / lam) * G_xi(1.0 - beta, params)
    F_val = F_xi(xi_val, params)
    return float(w(np.clip(1.0 - F_val, EPS, 1 - EPS), params))


# ─── Contact-point solvers ────────────────────────────────────────────────────

@dataclass
class ContactPoints:
    """Contact-point results for one parameter tuple."""
    scenario: int
    lam: float
    t0_lam: Optional[float] = None   # Scenario 1, 0 < lam < 1
    t0: Optional[float] = None       # Scenario 2, lam = 0
    t1_lam: Optional[float] = None   # Scenario 2, 0 < lam < 1
    t2_lam: Optional[float] = None   # Scenario 2, 0 < lam < 1 (= y(t1))

    # Root residuals
    residual_t0_lam: float = np.nan
    residual_t0: float = np.nan
    residual_t1_lam: float = np.nan


def solve_contact_points(
    alpha: float,
    beta: float,
    lam: float,
    scen: ScenarioResult,
    params: BSParams,
    tol: float = 1e-12,
    maxiter: int = 1000,
) -> ContactPoints:
    """
    Solve for contact points according to scenario and lambda regime.

    Parameters
    ----------
    alpha, beta, lam : RVaR parameters
    scen             : ScenarioResult from classify_scenario
    params           : BSParams
    tol              : bracket tolerance for brentq
    maxiter          : maximum iterations for brentq
    """
    wa = scen.wa
    wb = scen.wb

    cp = ContactPoints(scenario=scen.scenario, lam=lam)

    if scen.scenario == SCENARIO_1:
        if lam < EPS:
            # No interior root for Scenario 1, lambda = 0.
            pass
        elif abs(lam - 1.0) < EPS:
            # GOP: no contact points needed.
            pass
        else:
            # Solve f_lambda(s) = 0 on (w(beta), 1)
            lo = wb + 1e-9
            hi = 1.0 - 1e-9
            f_lo = f_lambda_eq(lo, alpha, beta, lam, params)
            f_hi = f_lambda_eq(hi, alpha, beta, lam, params)
            if f_lo * f_hi < 0:
                t0l = brentq(
                    f_lambda_eq, lo, hi, args=(alpha, beta, lam, params),
                    xtol=tol, maxiter=maxiter,
                )
                cp.t0_lam = t0l
                cp.residual_t0_lam = f_lambda_eq(t0l, alpha, beta, lam, params)
            else:
                # Try adaptive search for sign change
                grid = np.linspace(lo, hi, 500)
                vals = np.array([f_lambda_eq(s, alpha, beta, lam, params) for s in grid])
                sign_changes = np.where(np.diff(np.sign(vals)))[0]
                if len(sign_changes) > 0:
                    i = sign_changes[0]
                    t0l = brentq(
                        f_lambda_eq, grid[i], grid[i + 1],
                        args=(alpha, beta, lam, params),
                        xtol=tol, maxiter=maxiter,
                    )
                    cp.t0_lam = t0l
                    cp.residual_t0_lam = f_lambda_eq(t0l, alpha, beta, lam, params)

    else:  # SCENARIO_2
        if lam < EPS:
            # Solve g_0(s) = 0 on (w(alpha), w(beta))
            lo = wa + 1e-9
            hi = wb - 1e-9
            g_lo = g0_eq(lo, alpha, beta, params)
            g_hi = g0_eq(hi, alpha, beta, params)
            if g_lo * g_hi < 0:
                t0 = brentq(
                    g0_eq, lo, hi, args=(alpha, beta, params),
                    xtol=tol, maxiter=maxiter,
                )
                cp.t0 = t0
                cp.residual_t0 = g0_eq(t0, alpha, beta, params)
            else:
                grid = np.linspace(lo, hi, 500)
                vals = np.array([g0_eq(s, alpha, beta, params) for s in grid])
                sign_changes = np.where(np.diff(np.sign(vals)))[0]
                if len(sign_changes) > 0:
                    i = sign_changes[0]
                    t0 = brentq(
                        g0_eq, grid[i], grid[i + 1],
                        args=(alpha, beta, params),
                        xtol=tol, maxiter=maxiter,
                    )
                    cp.t0 = t0
                    cp.residual_t0 = g0_eq(t0, alpha, beta, params)

        elif abs(lam - 1.0) < EPS:
            # GOP
            pass
        else:
            # Solve h_lambda(s) = 0 on (underline_s, w(beta))
            lo = underline_s(alpha, beta, lam, params) + 1e-9
            hi = wb - 1e-9
            if lo >= hi:
                lo = wa + 1e-9

            h_lo = h_lambda_eq(lo, alpha, beta, lam, params)
            h_hi = h_lambda_eq(hi, alpha, beta, lam, params)
            if h_lo * h_hi < 0:
                t1l = brentq(
                    h_lambda_eq, lo, hi, args=(alpha, beta, lam, params),
                    xtol=tol, maxiter=maxiter,
                )
                cp.t1_lam = t1l
                cp.t2_lam = float(y_func(t1l, alpha, beta, lam, params))
                cp.residual_t1_lam = h_lambda_eq(t1l, alpha, beta, lam, params)
            else:
                grid = np.linspace(lo, hi, 500)
                vals = np.array([h_lambda_eq(s, alpha, beta, lam, params) for s in grid])
                sign_changes = np.where(np.diff(np.sign(vals)))[0]
                if len(sign_changes) > 0:
                    i = sign_changes[0]
                    t1l = brentq(
                        h_lambda_eq, grid[i], grid[i + 1],
                        args=(alpha, beta, lam, params),
                        xtol=tol, maxiter=maxiter,
                    )
                    cp.t1_lam = t1l
                    cp.t2_lam = float(y_func(t1l, alpha, beta, lam, params))
                    cp.residual_t1_lam = h_lambda_eq(t1l, alpha, beta, lam, params)

    return cp
