"""
Convex envelope delta_lambda of the transformed weighting function phi_lambda.

Two approaches are implemented:
  1. Analytical (contact-point-based): use the scenario-specific contact points
     to build the piecewise linear/curved envelope.
  2. Numerical (lower convex hull on a dense grid): diagnostic cross-check.

For diagnostic purposes, we compare the two and verify:
  - delta_lambda <= phi_lambda  (envelope dominance)
  - delta_lambda is convex      (second differences >= 0 on grid)
  - tangency / common-slope at all contact points

The right derivative of delta_lambda recovers the optimizer on the w-scale:
    H*(s; lambda, eta) = delta_lambda'(s) / eta
where eta = E[xi_T] / x.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.interpolate import interp1d

from src.model import BSParams, w, w_inv, EPS
from src.transforms import varphi_lambda, dvarphi_ds, A_lam
from src.scenarios import (
    ScenarioResult, ContactPoints, SCENARIO_1, SCENARIO_2
)


# ─── Numerical lower convex hull ─────────────────────────────────────────────

def lower_convex_hull(
    x_vals: np.ndarray, y_vals: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the lower convex hull (greatest convex minorant) of a point set.

    Uses Andrew's monotone chain algorithm on points sorted by x.

    Parameters
    ----------
    x_vals : sorted x-coordinates
    y_vals : corresponding y-coordinates

    Returns
    -------
    hull_x, hull_y : x and y coordinates of lower convex hull vertices
    """
    points = list(zip(x_vals, y_vals))
    points.sort(key=lambda p: (p[0], p[1]))

    lower: list[tuple[float, float]] = []
    for p in points:
        while (len(lower) >= 2 and
               cross_product(lower[-2], lower[-1], p) <= 0):
            lower.pop()
        lower.append(p)

    hull_x = np.array([p[0] for p in lower])
    hull_y = np.array([p[1] for p in lower])
    return hull_x, hull_y


def cross_product(
    O: tuple[float, float],
    A: tuple[float, float],
    B: tuple[float, float],
) -> float:
    """Cross product of OA and OB vectors."""
    return (A[0] - O[0]) * (B[1] - O[1]) - (A[1] - O[1]) * (B[0] - O[0])


def numerical_convex_envelope(
    s_grid: np.ndarray,
    alpha: float,
    beta: float,
    lam: float,
    params: BSParams,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the numerical lower convex envelope of phi_lambda on s_grid.

    Returns interpolated delta_lambda values on the original s_grid.

    Parameters
    ----------
    s_grid          : dense grid on (0, 1)
    alpha, beta, lam: RVaR parameters
    params          : BSParams

    Returns
    -------
    hull_s, hull_phi : vertices of lower convex hull (sparse)
    delta_lam_grid   : interpolated envelope on s_grid
    """
    phi_vals = varphi_lambda(s_grid, alpha, beta, lam, params)

    hull_s, hull_phi = lower_convex_hull(s_grid, phi_vals)

    # Interpolate back to s_grid (linear interpolation between hull vertices)
    interp = interp1d(hull_s, hull_phi, kind='linear',
                      bounds_error=False,
                      fill_value=(hull_phi[0], hull_phi[-1]))
    delta_grid = interp(s_grid)

    return hull_s, hull_phi, delta_grid


# ─── Analytical convex envelope (contact-point based) ────────────────────────

def analytical_convex_envelope(
    s_grid: np.ndarray,
    alpha: float,
    beta: float,
    lam: float,
    scen: ScenarioResult,
    cp: ContactPoints,
    params: BSParams,
) -> np.ndarray:
    """
    Build delta_lambda on s_grid using the scenario-specific contact-point
    characterization from the paper.

    The envelope is piecewise, with linear segments replacing the concave parts
    of phi_lambda.  The construction depends on scenario and lambda regime.

    Parameters
    ----------
    s_grid          : dense grid on (0, 1)
    alpha, beta, lam: RVaR parameters
    scen            : ScenarioResult
    cp              : ContactPoints
    params          : BSParams

    Returns
    -------
    delta_grid : delta_lambda evaluated on s_grid
    """
    wa = scen.wa
    wb = scen.wb

    phi_grid = varphi_lambda(s_grid, alpha, beta, lam, params)
    delta = phi_grid.copy()

    # ── GOP (lambda = 1) ──────────────────────────────────────────────────
    if abs(lam - 1.0) < EPS:
        # phi_1(s) is already convex
        return delta

    # ── Scenario 1, lambda = 0 ────────────────────────────────────────────
    if scen.scenario == SCENARIO_1 and lam < EPS:
        # Envelope is the linear chord from (w(alpha), phi(w(alpha))) to (1, phi(1)).
        # On [0, w(alpha)]: phi_0(s) = 0, which is already the envelope.
        # On [w(alpha), 1]: linear from phi_0(w(alpha)) to phi_0(1).
        phi_wa = float(varphi_lambda(wa, alpha, beta, lam, params))
        phi_1 = float(varphi_lambda(1.0 - EPS, alpha, beta, lam, params))
        slope_chord = (phi_1 - phi_wa) / (1.0 - EPS - wa)

        region = s_grid > wa
        delta[region] = phi_wa + slope_chord * (s_grid[region] - wa)
        return delta

    # ── Scenario 1, 0 < lambda < 1 ───────────────────────────────────────
    if scen.scenario == SCENARIO_1 and lam >= EPS:
        if cp.t0_lam is not None:
            t0l = cp.t0_lam
            phi_wa = float(varphi_lambda(wa, alpha, beta, lam, params))
            phi_t0 = float(varphi_lambda(t0l, alpha, beta, lam, params))
            slope = (phi_t0 - phi_wa) / (t0l - wa)

            # On (w(alpha), t0): linear
            region_linear = (s_grid > wa) & (s_grid <= t0l)
            delta[region_linear] = phi_wa + slope * (s_grid[region_linear] - wa)
        return delta

    # ── Scenario 2, lambda = 0 ────────────────────────────────────────────
    if scen.scenario == SCENARIO_2 and lam < EPS:
        if cp.t0 is not None:
            t0 = cp.t0
            # Envelope on [0, t0]: follows phi_0(s) = 0 (convex, no change).
            # At t0: tangent line has slope phi_0'(t0), touches phi_0 there.
            # On (t0, 1]: linear from (t0, phi_0(t0)) with slope phi_0'(t0).
            phi_t0 = float(varphi_lambda(t0, alpha, beta, 0.0, params))
            dphi_t0 = float(dvarphi_ds(t0, alpha, beta, 0.0, params))

            region = s_grid > t0
            delta[region] = phi_t0 + dphi_t0 * (s_grid[region] - t0)
        return delta

    # ── Scenario 2, 0 < lambda < 1 ───────────────────────────────────────
    if scen.scenario == SCENARIO_2 and lam >= EPS:
        if cp.t1_lam is not None and cp.t2_lam is not None:
            t1 = cp.t1_lam
            t2 = cp.t2_lam  # t2 = y(t1) > t1

            phi_t1 = float(varphi_lambda(t1, alpha, beta, lam, params))
            dphi_t1 = float(dvarphi_ds(t1, alpha, beta, lam, params))

            # On [t1, t2]: linear tangent from t1
            region = (s_grid >= t1) & (s_grid <= t2)
            delta[region] = phi_t1 + dphi_t1 * (s_grid[region] - t1)
        return delta

    return delta


# ─── Diagnostics on the envelope ─────────────────────────────────────────────

def envelope_diagnostics(
    s_grid: np.ndarray,
    delta_grid: np.ndarray,
    phi_grid: np.ndarray,
) -> dict:
    """
    Compute diagnostics on the convex envelope:
      - is_convex        : True if all second differences >= -tol
      - max_violation    : max(delta - phi) [should be <= 0]
      - min_margin       : min(phi - delta) [should be >= 0]

    Parameters
    ----------
    s_grid     : evaluation grid
    delta_grid : envelope values
    phi_grid   : phi_lambda values

    Returns
    -------
    dict of diagnostic metrics
    """
    ds = np.diff(s_grid)
    slopes = np.diff(delta_grid) / ds
    second_diff = np.diff(slopes)

    tol = 1e-6
    is_convex = bool(np.all(second_diff >= -tol))
    dominance_gap = phi_grid - delta_grid  # should be >= 0
    max_violation = float(np.max(delta_grid - phi_grid))  # should be <= 0
    min_margin = float(np.min(dominance_gap))             # should be >= 0

    return {
        "is_convex": is_convex,
        "max_violation_of_phi": max_violation,
        "min_margin_phi_minus_delta": min_margin,
        "convexity_min_second_diff": float(np.min(second_diff)),
    }
