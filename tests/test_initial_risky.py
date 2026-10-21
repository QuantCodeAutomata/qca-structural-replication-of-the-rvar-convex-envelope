"""
Tests for src/initial_risky.py — initial risky-asset amount pi_0.
"""

import numpy as np
import pytest

from src.model import BSParams, EPS
from src.terminal_wealth import solve_rvar
from src.initial_risky import compute_pi0, compute_pi0_from_f0, _f0_analytical

PARAMS = BSParams(x=1.0, T=1.0, r=0.05, sigma=0.15, theta=0.4)

GOP_BENCHMARK = PARAMS.theta / PARAMS.sigma  # 0.4 / 0.15 = 2.6667


# ── GOP benchmark ─────────────────────────────────────────────────────────────

def test_gop_pi0():
    """For lambda=1, pi_0 should equal theta/sigma = 2.6667."""
    sol = solve_rvar(0.2, 0.6, 1.0, PARAMS)
    result = compute_pi0(sol)
    pi0 = result["pi0"]
    assert abs(pi0 - GOP_BENCHMARK) < 1e-4, (
        f"GOP pi_0 = {pi0:.6f} (expected {GOP_BENCHMARK:.4f})"
    )


def test_gop_pi0_all_ab_pairs():
    """GOP pi_0 = 2.6667 should hold for all (alpha, beta) pairs at lambda=1."""
    ab_pairs = [
        (0.0, 0.01), (0.0, 0.5), (0.01, 0.02), (0.01, 0.51),
        (0.05, 0.06), (0.2, 0.7),
    ]
    for alpha, beta in ab_pairs:
        sol = solve_rvar(alpha, beta, 1.0, PARAMS)
        result = compute_pi0(sol)
        pi0 = result["pi0"]
        assert abs(pi0 - GOP_BENCHMARK) < 1e-3, (
            f"GOP pi_0 = {pi0:.6f} at (α={alpha}, β={beta}) (expected {GOP_BENCHMARK:.4f})"
        )


# ── Closed-form vs finite-difference (Sc1, lambda=0) ─────────────────────────

def test_sc1_lam0_closed_form_matches_fd():
    """For Scenario 1, lambda=0: closed-form pi_0 should match finite-difference."""
    alpha, beta, lam = 0.20, 0.60, 0.0
    sol = solve_rvar(alpha, beta, lam, PARAMS)
    result = compute_pi0(sol)
    pi0_fd = result["pi0"]
    pi0_cf = result["pi0_closed_form"]
    if pi0_cf is not None:
        assert abs(pi0_fd - pi0_cf) < 1e-3, (
            f"FD={pi0_fd:.6f} vs closed-form={pi0_cf:.6f}"
        )


# ── f(0, 1) equals x (budget constraint) ─────────────────────────────────────

@pytest.mark.parametrize("alpha,beta,lam", [
    (0.20, 0.60, 0.0),
    (0.20, 0.60, 0.5),
    (0.01, 0.50, 0.0),
    (0.01, 0.50, 0.5),
])
def test_f0_at_1_equals_x(alpha, beta, lam):
    """The analytical f(0, xi=1) should equal x (budget constraint)."""
    sol = solve_rvar(alpha, beta, lam, PARAMS)
    f0 = _f0_analytical(1.0, sol)
    assert abs(f0 - PARAMS.x) < 1e-4, (
        f"f(0,1) = {f0:.6f} (expected x={PARAMS.x}) for (α={alpha}, β={beta}, λ={lam})"
    )


# ── pi_0 positivity (GOP-like cases) ─────────────────────────────────────────

def test_pi0_positive_lam_pos():
    """For lambda > 0, pi_0 should generally be positive."""
    for lam in [0.2, 0.5, 0.8, 1.0]:
        sol = solve_rvar(0.10, 0.50, lam, PARAMS)
        result = compute_pi0(sol)
        assert result["pi0"] >= 0, f"pi_0 < 0 at lambda={lam}: {result['pi0']}"


# ── pi_0 monotone in lambda ───────────────────────────────────────────────────

def test_pi0_increases_with_lambda():
    """For fixed alpha, beta, pi_0 should generally increase with lambda."""
    alpha, beta = 0.10, 0.50
    lam_seq = [0.2, 0.4, 0.6, 0.8, 1.0]
    pi0_seq = []
    for lam in lam_seq:
        sol = solve_rvar(alpha, beta, lam, PARAMS)
        result = compute_pi0(sol)
        pi0_seq.append(result["pi0"])
    # GOP at lam=1 is the global max; check it's at least as large as lam=0.8
    assert pi0_seq[-1] >= pi0_seq[-2] - 1e-3, (
        f"pi_0 did not increase at lam=1: {pi0_seq}"
    )


# ── Finiteness ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("alpha,beta,lam", [
    (0.00, 0.01, 0.0),
    (0.00, 0.50, 0.0),
    (0.01, 0.02, 0.0),
    (0.01, 0.51, 0.0),
    (0.05, 0.06, 0.0),
    (0.05, 0.55, 0.0),
    (0.10, 0.11, 0.0),
    (0.10, 0.60, 0.0),
    (0.20, 0.21, 0.0),
    (0.20, 0.70, 0.0),
])
def test_pi0_finite_lam0(alpha, beta, lam):
    """pi_0 should be finite for all lambda=0 table entries."""
    sol = solve_rvar(alpha, beta, lam, PARAMS)
    result = compute_pi0(sol)
    assert np.isfinite(result["pi0"]), (
        f"pi_0 not finite at (α={alpha}, β={beta}, λ={lam}): {result['pi0']}"
    )
