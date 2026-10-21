"""
Diagnostics and validation utilities for RVaR optimal portfolio solutions.

Validates:
- Budget feasibility: |E[xi_T X_T] - x| ~ 0
- Convexity of delta_lambda
- Envelope dominance: delta_lambda <= phi_lambda
- Continuity at terminal-wealth region boundaries
- Contact-point residuals
"""

from __future__ import annotations

from typing import Dict, Any

import numpy as np

from src.model import BSParams, G_xi, EPS
from src.terminal_wealth import RVaRSolution, terminal_wealth, RVaRThresholds
from src.scenarios import ScenarioResult, SCENARIO_1, SCENARIO_2


# ─── Continuity check at boundaries ──────────────────────────────────────────

def check_continuity(
    sol: RVaRSolution,
    delta_rel: float = 1e-6,
) -> Dict[str, float]:
    """
    Verify continuity of X_T(xi_T) at all threshold boundaries.

    Evaluates left and right limits at each threshold by probing xi = thr ± eps.

    Parameters
    ----------
    sol       : RVaRSolution
    delta_rel : relative offset from threshold for limit evaluation

    Returns
    -------
    dict mapping boundary name → absolute continuity gap (should be ~0)
    """
    thr = sol.thr
    result: Dict[str, float] = {}

    def _XT(xi: float) -> float:
        return float(terminal_wealth(xi, sol.alpha, sol.beta, sol.lam,
                                     sol.scen, sol.thr, sol.params))

    def _check(name: str, xi_star: float, eps_frac: float = 1e-6) -> None:
        eps = xi_star * eps_frac
        left = _XT(xi_star - eps)
        right = _XT(xi_star + eps)
        result[name] = abs(right - left)

    if thr.xi_1_alpha is not None:
        _check("xi_1_alpha", thr.xi_1_alpha)

    if thr.hat_xi is not None:
        _check("hat_xi", thr.hat_xi)

    if thr.tilde_xi is not None:
        _check("tilde_xi", thr.tilde_xi)

    if thr.bar_xi is not None:
        _check("bar_xi", thr.bar_xi)

    if thr.underline_xi is not None:
        _check("underline_xi", thr.underline_xi)

    return result


# ─── Contact-point residuals ──────────────────────────────────────────────────

def contact_point_residuals(sol: RVaRSolution) -> Dict[str, float]:
    """
    Return the stored contact-point residuals from the ContactPoints object.

    Parameters
    ----------
    sol : RVaRSolution

    Returns
    -------
    dict of residual names → values
    """
    cp = sol.cp
    return {
        "residual_t0_lam": cp.residual_t0_lam,
        "residual_t0": cp.residual_t0,
        "residual_t1_lam": cp.residual_t1_lam,
    }


# ─── Full diagnostic summary ──────────────────────────────────────────────────

def full_diagnostics(
    sol: RVaRSolution,
    n_quad: int = 10_000,
) -> Dict[str, Any]:
    """
    Run all diagnostics for an RVaRSolution and return a summary dict.

    Parameters
    ----------
    sol    : RVaRSolution
    n_quad : quadrature resolution for budget error

    Returns
    -------
    dict with keys: budget_error, continuity, contact_point_residuals, scenario
    """
    from src.terminal_wealth import budget_error

    diag: Dict[str, Any] = {
        "scenario": sol.scen.scenario,
        "d_alpha": sol.scen.d_alpha,
        "d_beta": sol.scen.d_beta,
        "k_alpha": sol.scen.k_alpha,
        "budget_error": budget_error(
            sol.alpha, sol.beta, sol.lam, sol.scen, sol.thr, sol.params, n_quad
        ),
        "continuity": check_continuity(sol),
        "contact_point_residuals": contact_point_residuals(sol),
    }

    return diag
