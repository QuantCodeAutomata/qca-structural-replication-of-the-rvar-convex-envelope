"""
Transformed weighting function phi_lambda for RVaR and related quantities.

For RVaR with parameters (alpha, beta, lambda) the weighting measure is
    Phi_{alpha,beta}(du) = 1/(beta-alpha) * 1_{[alpha,beta]}(u) du

The transformed weighting function on the w-scale is piecewise:

    phi_lambda(s) = lambda * w_inv(s)                                for s in [0, w(alpha)]
    phi_lambda(s) = A_lambda * w_inv(s) - (1-lambda)*alpha/(beta-alpha)  for s in (w(alpha), w(beta)]
    phi_lambda(s) = lambda * w_inv(s) + (1-lambda)                   for s in (w(beta), 1]

where A_lambda = lambda + (1-lambda)/(beta-alpha).

Derivatives d/ds of each branch use the chain-rule formula:
    d/ds [w_inv(s)] = phi_norm(Phi^{-1}(s) - theta*sqrt(T)) / phi_norm(Phi^{-1}(s))

Boundary slopes:
    d_alpha = phi_lambda'(w(alpha)+)  [right-derivative at w(alpha)]
    d_beta  = phi_lambda'(w(beta)+)   [right-derivative at w(beta)]
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src.model import BSParams, w, w_inv, EPS


# ─── Coefficient ─────────────────────────────────────────────────────────────

def A_lam(lam: float, alpha: float, beta: float) -> float:
    """A_lambda = lambda + (1-lambda)/(beta-alpha)."""
    return lam + (1.0 - lam) / (beta - alpha)


# ─── Derivative of w_inv ─────────────────────────────────────────────────────

def _dw_inv_ds(s: float | np.ndarray, params: BSParams) -> float | np.ndarray:
    """
    d/ds w_inv(s) = phi(Phi^{-1}(s) - theta*sqrt(T)) / phi(Phi^{-1}(s))

    where phi is the standard-normal PDF.
    """
    s = np.clip(s, EPS, 1 - EPS)
    p = norm.ppf(s)
    return norm.pdf(p - params.theta * np.sqrt(params.T)) / norm.pdf(p)


# ─── Weighting function ───────────────────────────────────────────────────────

def varphi_lambda(
    s: float | np.ndarray,
    alpha: float,
    beta: float,
    lam: float,
    params: BSParams,
) -> float | np.ndarray:
    """
    Transformed weighting function phi_lambda(s) for RVaR.

    Piecewise definition on three regions separated by w(alpha) and w(beta).

    Parameters
    ----------
    s       : point(s) in [0, 1]
    alpha   : lower RVaR tail probability (0 <= alpha < beta <= 1)
    beta    : upper RVaR tail probability
    lam     : lambda weighting coefficient in [0, 1]
    params  : BSParams instance
    """
    scalar = np.isscalar(s)
    s = np.atleast_1d(np.array(s, dtype=float))
    s_clipped = np.clip(s, EPS, 1 - EPS)

    wa = w(alpha, params) if alpha > EPS else 0.0
    wb = w(beta, params)
    Al = A_lam(lam, alpha, beta)

    wi = w_inv(s_clipped, params)  # w_inv evaluated at all s

    result = np.zeros_like(s, dtype=float)

    region1 = s <= wa
    region2 = (s > wa) & (s <= wb)
    region3 = s > wb

    result[region1] = lam * wi[region1]
    result[region2] = (
        Al * wi[region2] - (1.0 - lam) * alpha / (beta - alpha)
    )
    result[region3] = lam * wi[region3] + (1.0 - lam)

    return float(result[0]) if scalar else result


def dvarphi_ds(
    s: float | np.ndarray,
    alpha: float,
    beta: float,
    lam: float,
    params: BSParams,
) -> float | np.ndarray:
    """
    Derivative of phi_lambda(s) with respect to s.

    Piecewise:
        d_s phi = lam * dw_inv_ds(s)              for s in [0, w(alpha)]
        d_s phi = A_lam * dw_inv_ds(s)            for s in (w(alpha), w(beta)]
        d_s phi = lam * dw_inv_ds(s)              for s in (w(beta), 1]

    Parameters
    ----------
    s       : point(s) in (0, 1)
    alpha, beta, lam, params : see varphi_lambda
    """
    scalar = np.isscalar(s)
    s = np.atleast_1d(np.array(s, dtype=float))
    s_clipped = np.clip(s, EPS, 1 - EPS)

    wa = w(alpha, params) if alpha > EPS else 0.0
    wb = w(beta, params)
    Al = A_lam(lam, alpha, beta)

    dw = _dw_inv_ds(s_clipped, params)

    result = np.zeros_like(s, dtype=float)

    region1 = s <= wa
    region2 = (s > wa) & (s <= wb)
    region3 = s > wb

    result[region1] = lam * dw[region1]
    result[region2] = Al * dw[region2]
    result[region3] = lam * dw[region3]

    return float(result[0]) if scalar else result


# ─── Boundary slopes ──────────────────────────────────────────────────────────

def slope_d_alpha(alpha: float, beta: float, lam: float, params: BSParams) -> float:
    """
    Right-derivative of phi_lambda at w(alpha):
        d_alpha = A_lambda * dw_inv_ds(w(alpha)+)

    Numerically evaluated just inside (w(alpha), w(beta)).
    """
    wa = w(alpha, params) if alpha > EPS else 0.0
    s_probe = wa + 1e-8
    return float(dvarphi_ds(s_probe, alpha, beta, lam, params))


def slope_d_beta(alpha: float, beta: float, lam: float, params: BSParams) -> float:
    """
    Right-derivative of phi_lambda at w(beta):
        d_beta = lambda * dw_inv_ds(w(beta)+)

    Numerically evaluated just inside (w(beta), 1).
    """
    wb = w(beta, params)
    s_probe = wb + 1e-8
    return float(dvarphi_ds(s_probe, alpha, beta, lam, params))


# ─── y(s) function ────────────────────────────────────────────────────────────

def y_func(
    s: float | np.ndarray,
    alpha: float,
    beta: float,
    lam: float,
    params: BSParams,
) -> float | np.ndarray:
    """
    y(s) for s in [w(alpha), w(beta)].

    If lambda > 0:
        y(s) = w(1 - F_xi( (lambda/A_lambda) * G_xi(1 - w_inv(s)) ))

    If lambda = 0:
        y(s) = 1  (by convention from the paper)

    Parameters
    ----------
    s       : point(s) in [w(alpha), w(beta)]
    alpha, beta, lam, params : model/RVaR parameters
    """
    from src.model import G_xi, F_xi, w as w_func

    if lam < EPS:
        return np.ones_like(np.atleast_1d(s), dtype=float) if not np.isscalar(s) else 1.0

    scalar = np.isscalar(s)
    s = np.atleast_1d(np.array(s, dtype=float))

    Al = A_lam(lam, alpha, beta)
    ratio = lam / Al

    wi = w_inv(s, params)               # w_inv(s)
    gxi_arg = np.clip(1.0 - wi, EPS, 1 - EPS)
    g = G_xi(gxi_arg, params)           # G_xi(1 - w_inv(s))
    xi_val = ratio * g                  # (lambda/A_lambda) * G_xi(1 - w_inv(s))

    F_val = F_xi(xi_val, params)        # F_xi(...)
    one_minus_F = np.clip(1.0 - F_val, EPS, 1 - EPS)
    result = w_func(one_minus_F, params)  # w(1 - F_xi(...))

    return float(result[0]) if scalar else result


# ─── k(s) and k_alpha ────────────────────────────────────────────────────────

def k_func(
    s: float | np.ndarray,
    alpha: float,
    beta: float,
    lam: float,
    params: BSParams,
) -> float | np.ndarray:
    """
    Slope of chord from (s, phi_lambda(s)) to (y(s), phi_lambda(y(s))).

        k(s) = (phi_lambda(y(s)) - phi_lambda(s)) / (y(s) - s)

    for s in (w(alpha), w(beta)).
    """
    scalar = np.isscalar(s)
    s = np.atleast_1d(np.array(s, dtype=float))

    ys = y_func(s, alpha, beta, lam, params)
    phi_s = varphi_lambda(s, alpha, beta, lam, params)
    phi_y = varphi_lambda(ys, alpha, beta, lam, params)

    denom = ys - s
    # Avoid division by zero; np.divide with `where` skips flagged entries
    safe = np.abs(denom) > 1e-15
    result = np.full_like(denom, np.nan)
    np.divide(phi_y - phi_s, denom, out=result, where=safe)

    return float(result[0]) if scalar else result


def k_alpha_value(
    alpha: float,
    beta: float,
    lam: float,
    params: BSParams,
    n_probe: int = 20,
) -> float:
    """
    Limiting value k_alpha = lim_{s -> w(alpha)+} k(s).

    Approximated numerically by evaluating k(s) at points approaching w(alpha)
    from above and extrapolating or taking the smallest probe value.
    """
    wa = w(alpha, params) if alpha > EPS else 0.0
    if lam < EPS:
        # For lambda=0, k(s) = (phi_0(y(s)) - phi_0(s)) / (y(s) - s)
        # Since y(s) = 1 when lambda=0:
        # k(s) = (phi_0(1) - phi_0(s)) / (1 - s)
        # At s -> w(alpha)+: evaluates the chord slope from w(alpha) to 1.
        s_probe = wa + 1e-7
        return float(k_func(s_probe, alpha, beta, lam, params))

    # Approach w(alpha) from above using geometrically spaced probes
    probes = wa + np.logspace(-9, -5, n_probe)
    wb = w(beta, params)
    probes = probes[probes < wb]
    if len(probes) == 0:
        return np.nan

    k_vals = k_func(probes, alpha, beta, lam, params)
    # Return the limit estimate (value at finest probe)
    return float(k_vals[0])
