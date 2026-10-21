"""
Piecewise optimal terminal-wealth structures for RVaR optimization.

The optimal terminal wealth X_T is a function of the terminal SPD xi_T and
depends on the scenario and lambda regime.  Four cases:

Scenario 1, lambda = 0:
    X_T = 0                         for xi_T > xi_{1-alpha}
    X_T = X_Sc1_lam0               for 0 < xi_T <= xi_{1-alpha}
    where X_Sc1_lam0 = x / (E[xi_T] * (1 - w(alpha)))

Scenario 1, 0 < lambda < 1:
    X_T = lambda * x / xi_T        for xi_T > xi_{1-alpha}
    X_T = hat_X_RVaR               for hat_xi < xi_T <= xi_{1-alpha}
    X_T = lambda * x / xi_T        for 0 < xi_T <= hat_xi
    where hat_xi = G_xi(1 - w_inv(t0_lam))
          hat_X  = lambda * x / hat_xi

Scenario 2, lambda = 0:
    X_T = 0                         for xi_T > xi_{1-alpha}
    X_T = x / ((beta-alpha) * xi_T) for tilde_xi < xi_T <= xi_{1-alpha}
    X_T = tilde_X_RVaR             for 0 < xi_T <= tilde_xi
    where tilde_xi = G_xi(1 - w_inv(t0))
          tilde_X  = x / ((beta-alpha) * tilde_xi)

Scenario 2, 0 < lambda < 1:
    X_T = lambda * x / xi_T        for xi_T >= xi_{1-alpha}
    X_T = A_lambda * x / xi_T      for bar_xi <= xi_T < xi_{1-alpha}
    X_T = underline_X              for underline_xi <= xi_T < bar_xi
    X_T = lambda * x / xi_T        for 0 < xi_T < underline_xi
    where bar_xi       = G_xi(1 - w_inv(t1_lam))
          underline_xi = G_xi(1 - w_inv(t2_lam))  = (lambda/A_lambda) * bar_xi
          underline_X  = A_lambda * x / bar_xi = lambda * x / underline_xi

lambda = 1 (GOP):
    X_T = x / xi_T  (for all xi_T > 0)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.model import BSParams, G_xi, F_xi, w, w_inv, EPS
from src.scenarios import ContactPoints, SCENARIO_1, SCENARIO_2, ScenarioResult
from src.transforms import A_lam


# ─── Threshold computation ────────────────────────────────────────────────────

@dataclass
class RVaRThresholds:
    """SPD threshold values separating payoff regions."""
    xi_1_alpha: float           # G_xi(1 - alpha): always present

    # Scenario 1, 0 < lam < 1
    hat_xi: Optional[float] = None
    hat_X: Optional[float] = None

    # Scenario 2, lam = 0
    tilde_xi: Optional[float] = None
    tilde_X: Optional[float] = None

    # Scenario 2, 0 < lam < 1
    bar_xi: Optional[float] = None
    underline_xi: Optional[float] = None
    underline_X: Optional[float] = None

    # Scenario 1, lam = 0
    X_Sc1_lam0: Optional[float] = None


def compute_thresholds(
    alpha: float,
    beta: float,
    lam: float,
    scen: ScenarioResult,
    cp: ContactPoints,
    params: BSParams,
) -> RVaRThresholds:
    """
    Compute SPD threshold values from contact points and model parameters.

    Parameters
    ----------
    alpha, beta, lam : RVaR parameters
    scen             : ScenarioResult
    cp               : ContactPoints
    params           : BSParams
    """
    x = params.x
    Al = A_lam(lam, alpha, beta)

    xi_1a = G_xi(np.clip(1.0 - alpha, EPS, 1 - EPS), params)
    thr = RVaRThresholds(xi_1_alpha=xi_1a)

    if abs(lam - 1.0) < EPS:
        # GOP: no additional thresholds needed
        return thr

    if scen.scenario == SCENARIO_1:
        if lam < EPS:
            # Constant payoff level
            thr.X_Sc1_lam0 = x / (params.E_xi * (1.0 - w(float(alpha), params)
                                                   if alpha > EPS else 1.0))
        else:
            if cp.t0_lam is not None:
                wi_t0 = float(w_inv(cp.t0_lam, params))
                thr.hat_xi = G_xi(np.clip(1.0 - wi_t0, EPS, 1 - EPS), params)
                thr.hat_X = lam * x / thr.hat_xi

    else:  # SCENARIO_2
        if lam < EPS:
            if cp.t0 is not None:
                wi_t0 = float(w_inv(cp.t0, params))
                thr.tilde_xi = G_xi(np.clip(1.0 - wi_t0, EPS, 1 - EPS), params)
                thr.tilde_X = x / ((beta - alpha) * thr.tilde_xi)
        else:
            if cp.t1_lam is not None and cp.t2_lam is not None:
                wi_t1 = float(w_inv(cp.t1_lam, params))
                wi_t2 = float(w_inv(cp.t2_lam, params))
                thr.bar_xi = G_xi(np.clip(1.0 - wi_t1, EPS, 1 - EPS), params)
                thr.underline_xi = G_xi(np.clip(1.0 - wi_t2, EPS, 1 - EPS), params)
                thr.underline_X = Al * x / thr.bar_xi  # = lambda * x / underline_xi

    return thr


# ─── Terminal wealth function ─────────────────────────────────────────────────

def terminal_wealth(
    xi_T: float | np.ndarray,
    alpha: float,
    beta: float,
    lam: float,
    scen: ScenarioResult,
    thr: RVaRThresholds,
    params: BSParams,
) -> float | np.ndarray:
    """
    Piecewise optimal terminal wealth X_T as a function of xi_T.

    Parameters
    ----------
    xi_T            : terminal state-price density value(s)
    alpha, beta, lam: RVaR parameters
    scen            : ScenarioResult
    thr             : RVaRThresholds
    params          : BSParams

    Returns
    -------
    X_T             : optimal terminal wealth for each xi_T
    """
    scalar = np.isscalar(xi_T)
    xi_T = np.atleast_1d(np.array(xi_T, dtype=float))
    x = params.x
    Al = A_lam(lam, alpha, beta)

    result = np.zeros_like(xi_T, dtype=float)

    # ── GOP (lambda = 1) ──────────────────────────────────────────────────
    if abs(lam - 1.0) < EPS:
        result = x / xi_T
        return float(result[0]) if scalar else result

    # ── Scenario 1, lambda = 0 ────────────────────────────────────────────
    if scen.scenario == SCENARIO_1 and lam < EPS:
        inside = xi_T <= thr.xi_1_alpha
        result[inside] = thr.X_Sc1_lam0
        # result[~inside] = 0  (already zero)
        return float(result[0]) if scalar else result

    # ── Scenario 1, 0 < lambda < 1 ───────────────────────────────────────
    if scen.scenario == SCENARIO_1 and lam >= EPS:
        if thr.hat_xi is not None and thr.hat_X is not None:
            region_gop_hi = xi_T > thr.xi_1_alpha
            region_flat = (xi_T > thr.hat_xi) & (xi_T <= thr.xi_1_alpha)
            region_gop_lo = xi_T <= thr.hat_xi

            result[region_gop_hi] = lam * x / xi_T[region_gop_hi]
            result[region_flat] = thr.hat_X
            result[region_gop_lo] = lam * x / xi_T[region_gop_lo]
        else:
            # Fallback: full GOP
            result = lam * x / xi_T
        return float(result[0]) if scalar else result

    # ── Scenario 2, lambda = 0 ────────────────────────────────────────────
    if scen.scenario == SCENARIO_2 and lam < EPS:
        if thr.tilde_xi is not None and thr.tilde_X is not None:
            region_zero = xi_T > thr.xi_1_alpha
            region_gop = (xi_T > thr.tilde_xi) & (xi_T <= thr.xi_1_alpha)
            region_flat = xi_T <= thr.tilde_xi

            result[region_zero] = 0.0
            result[region_gop] = x / ((beta - alpha) * xi_T[region_gop])
            result[region_flat] = thr.tilde_X
        else:
            # Fallback: scaled GOP
            inside = xi_T <= thr.xi_1_alpha
            result[inside] = x / ((beta - alpha) * xi_T[inside])
        return float(result[0]) if scalar else result

    # ── Scenario 2, 0 < lambda < 1 ───────────────────────────────────────
    if scen.scenario == SCENARIO_2 and lam >= EPS:
        if thr.bar_xi is not None and thr.underline_xi is not None:
            region_gop_lo = xi_T < thr.underline_xi
            region_flat = (xi_T >= thr.underline_xi) & (xi_T < thr.bar_xi)
            region_Agop = (xi_T >= thr.bar_xi) & (xi_T < thr.xi_1_alpha)
            region_gop_hi = xi_T >= thr.xi_1_alpha

            result[region_gop_lo] = lam * x / xi_T[region_gop_lo]
            result[region_flat] = thr.underline_X
            result[region_Agop] = Al * x / xi_T[region_Agop]
            result[region_gop_hi] = lam * x / xi_T[region_gop_hi]
        else:
            # Fallback
            result = lam * x / xi_T
        return float(result[0]) if scalar else result

    return float(result[0]) if scalar else result


# ─── Budget validation ────────────────────────────────────────────────────────

def budget_error(
    alpha: float,
    beta: float,
    lam: float,
    scen: ScenarioResult,
    thr: RVaRThresholds,
    params: BSParams,
    n_quad: int = 10_000,
) -> float:
    """
    Numerical budget error: |E[xi_T * X_T] - x|.

    Uses a fine quantile grid for numerical integration via the quantile transform.

    Parameters
    ----------
    n_quad  : number of quadrature points
    """
    u_grid = np.linspace(EPS, 1 - EPS, n_quad)
    xi_grid = G_xi(u_grid, params)
    XT_grid = terminal_wealth(xi_grid, alpha, beta, lam, scen, thr, params)

    # E[xi_T X_T] approximated by trapezoidal rule over quantile u
    integrand = xi_grid * XT_grid  # integrand(u) = G_xi(u) * X_T(G_xi(u))
    integral = np.trapz(integrand, u_grid)

    return abs(integral - params.x)


# ─── Full solve for one parameter tuple ──────────────────────────────────────

@dataclass
class RVaRSolution:
    """Complete solution for one (alpha, beta, lambda) parameter tuple."""
    alpha: float
    beta: float
    lam: float
    scen: ScenarioResult
    cp: ContactPoints
    thr: RVaRThresholds
    params: BSParams

    def terminal_wealth(self, xi_T: float | np.ndarray) -> float | np.ndarray:
        """Evaluate optimal X_T at given xi_T values."""
        return terminal_wealth(xi_T, self.alpha, self.beta, self.lam,
                               self.scen, self.thr, self.params)

    def budget_error(self, n_quad: int = 10_000) -> float:
        """Compute budget validation error."""
        return budget_error(self.alpha, self.beta, self.lam,
                            self.scen, self.thr, self.params, n_quad)


def solve_rvar(
    alpha: float,
    beta: float,
    lam: float,
    params: BSParams,
) -> RVaRSolution:
    """
    Full RVaR portfolio optimization solution.

    Classifies the scenario, solves contact points, computes thresholds,
    and returns an RVaRSolution object.

    Parameters
    ----------
    alpha, beta : RVaR parameters (0 <= alpha < beta <= 1)
    lam         : lambda in [0, 1]
    params      : BSParams
    """
    from src.scenarios import classify_scenario, solve_contact_points

    scen = classify_scenario(alpha, beta, lam, params)
    cp = solve_contact_points(alpha, beta, lam, scen, params)
    thr = compute_thresholds(alpha, beta, lam, scen, cp, params)

    return RVaRSolution(
        alpha=alpha, beta=beta, lam=lam,
        scen=scen, cp=cp, thr=thr, params=params,
    )
