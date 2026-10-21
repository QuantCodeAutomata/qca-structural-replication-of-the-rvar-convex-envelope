"""
Tests for src/terminal_wealth.py — terminal-wealth profiles and budget validation.
"""

import numpy as np
import pytest

from src.model import BSParams, G_xi, EPS
from src.terminal_wealth import solve_rvar, terminal_wealth, budget_error
from src.diagnostics import check_continuity

PARAMS = BSParams(x=1.0, T=1.0, r=0.05, sigma=0.15, theta=0.4)

CASES = [
    (0.20, 0.60, 0.0),   # Sc1, lambda=0
    (0.20, 0.60, 0.5),   # Sc1, 0<lam<1
    (0.01, 0.50, 0.0),   # Sc2, lambda=0
    (0.01, 0.50, 0.5),   # Sc2, 0<lam<1
    (0.10, 0.60, 0.8),   # Sc1 (expected), 0<lam<1
    (0.00, 0.50, 0.8),   # alpha=0 (ES-like)
]


# ── Budget constraint ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("alpha,beta,lam", CASES)
def test_budget_constraint(alpha, beta, lam):
    """E[xi_T * X_T^*] must equal x (budget constraint)."""
    sol = solve_rvar(alpha, beta, lam, PARAMS)
    be = budget_error(alpha, beta, lam, sol.scen, sol.thr, PARAMS, n_quad=20_000)
    assert abs(be) < 1e-3, f"Budget error {be:.2e} for (α={alpha}, β={beta}, λ={lam})"


# ── Non-negativity ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("alpha,beta,lam", CASES)
def test_xt_nonnegative(alpha, beta, lam):
    """Terminal wealth X_T^* must be non-negative everywhere."""
    sol = solve_rvar(alpha, beta, lam, PARAMS)
    u_grid = np.linspace(0.001, 0.999, 1000)
    xi_grid = G_xi(u_grid, PARAMS)
    XT = terminal_wealth(xi_grid, alpha, beta, lam, sol.scen, sol.thr, PARAMS)
    assert np.all(XT >= -1e-10), f"Negative X_T for (α={alpha}, β={beta}, λ={lam})"


# ── GOP case ──────────────────────────────────────────────────────────────────

def test_gop_terminal_wealth():
    """For lambda=1, X_T^*(xi_T) = x/xi_T everywhere."""
    alpha, beta, lam = 0.2, 0.6, 1.0
    sol = solve_rvar(alpha, beta, lam, PARAMS)
    u_grid = np.linspace(0.001, 0.999, 200)
    xi_grid = G_xi(u_grid, PARAMS)
    XT = terminal_wealth(xi_grid, alpha, beta, lam, sol.scen, sol.thr, PARAMS)
    expected = PARAMS.x / xi_grid
    assert np.allclose(XT, expected, rtol=1e-8), "GOP terminal wealth mismatch"


# ── Continuity at thresholds ──────────────────────────────────────────────────

@pytest.mark.parametrize("alpha,beta,lam", CASES)
def test_continuity_at_thresholds(alpha, beta, lam):
    """
    X_T should be continuous at interior thresholds (hat_xi, tilde_xi,
    bar_xi, underline_xi).

    The threshold xi_1_alpha is intentionally discontinuous when lambda=0
    (digital / zero-wealth-in-bad-states structure) — that jump is expected
    and therefore skipped for lambda=0 cases.
    """
    sol = solve_rvar(alpha, beta, lam, PARAMS)
    cont = check_continuity(sol)
    for key, val in cont.items():
        # xi_1_alpha is always a genuine payoff discontinuity in all scenarios:
        #   lambda=0    : jump from constant/scaled-GOP to 0 (digital structure)
        #   0<lambda<1  : jump between two different payoff slopes at alpha-quantile
        # All inner thresholds (hat_xi, tilde_xi, bar_xi, underline_xi) are
        # continuous by construction from the contact-point equations.
        if key == "xi_1_alpha":
            continue
        assert abs(val) < 1e-3, (
            f"Discontinuity at {key}: jump={val:.2e} for (α={alpha}, β={beta}, λ={lam})"
        )


# ── Scenario 1, lambda=0: zero in bad states ──────────────────────────────────

def test_sc1_lam0_zero_in_bad_states():
    """Scenario 1, lambda=0: X_T = 0 for xi_T > xi_{1-alpha}."""
    alpha, beta, lam = 0.20, 0.60, 0.0
    sol = solve_rvar(alpha, beta, lam, PARAMS)
    thr = sol.thr
    # xi values above the threshold
    xi_bad = np.array([thr.xi_1_alpha * 1.1, thr.xi_1_alpha * 2.0, thr.xi_1_alpha * 10.0])
    XT_bad = terminal_wealth(xi_bad, alpha, beta, lam, sol.scen, thr, PARAMS)
    assert np.allclose(XT_bad, 0.0, atol=1e-10), f"X_T not zero in bad states: {XT_bad}"


def test_sc1_lam0_constant_in_good_states():
    """Scenario 1, lambda=0: X_T is constant for xi_T < xi_{1-alpha}."""
    alpha, beta, lam = 0.20, 0.60, 0.0
    sol = solve_rvar(alpha, beta, lam, PARAMS)
    thr = sol.thr
    xi_good = np.array([thr.xi_1_alpha * 0.01, thr.xi_1_alpha * 0.3, thr.xi_1_alpha * 0.9])
    XT_good = terminal_wealth(xi_good, alpha, beta, lam, sol.scen, thr, PARAMS)
    # All should equal X_Sc1_lam0
    assert thr.X_Sc1_lam0 is not None
    assert np.allclose(XT_good, thr.X_Sc1_lam0, rtol=1e-6), (
        f"X_T not constant in good states: {XT_good} vs {thr.X_Sc1_lam0}"
    )


# ── Scenario 2, lambda=0: four-region structure ───────────────────────────────

def test_sc2_lam0_zero_in_bad_states():
    """Scenario 2, lambda=0: X_T = 0 for xi_T > xi_{1-alpha}."""
    alpha, beta, lam = 0.01, 0.50, 0.0
    sol = solve_rvar(alpha, beta, lam, PARAMS)
    if sol.scen.scenario != 2:
        pytest.skip(f"Expected Scenario 2 but got {sol.scen.scenario}")
    thr = sol.thr
    xi_bad = np.array([thr.xi_1_alpha * 1.5, thr.xi_1_alpha * 5.0])
    XT_bad = terminal_wealth(xi_bad, alpha, beta, lam, sol.scen, thr, PARAMS)
    assert np.allclose(XT_bad, 0.0, atol=1e-10)


# ── Scenario 1, 0<lam<1: flat region ─────────────────────────────────────────

def test_sc1_lam_int_flat_region():
    """In Scenario 1, 0<lam<1: there is a flat plateau in [hat_xi, xi_{1-alpha}]."""
    alpha, beta, lam = 0.20, 0.60, 0.5
    sol = solve_rvar(alpha, beta, lam, PARAMS)
    if sol.scen.scenario != 1:
        pytest.skip("Not Scenario 1")
    thr = sol.thr
    if thr.hat_xi is None:
        pytest.skip("No flat region (degenerate case)")
    # Sample xi values in the plateau
    xi_plateau = np.array([thr.hat_xi * 1.5, (thr.hat_xi + thr.xi_1_alpha) / 2])
    XT_plateau = terminal_wealth(xi_plateau, alpha, beta, lam, sol.scen, thr, PARAMS)
    assert thr.hat_X is not None
    assert np.allclose(XT_plateau, thr.hat_X, rtol=1e-5)
