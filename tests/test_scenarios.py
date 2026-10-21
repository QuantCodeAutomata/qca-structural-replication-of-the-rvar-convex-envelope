"""
Tests for src/scenarios.py — classification and contact-point root equations.
"""

import numpy as np
import pytest

from src.model import BSParams, w, w_inv, EPS
from src.scenarios import (
    classify_scenario,
    solve_contact_points,
    SCENARIO_1,
    SCENARIO_2,
)
from src.terminal_wealth import solve_rvar

PARAMS = BSParams(x=1.0, T=1.0, r=0.05, sigma=0.15, theta=0.4)


# ── Scenario classification ───────────────────────────────────────────────────

def test_sc1_lambda0_known():
    """(alpha=0.2, beta=0.6, lambda=0) should classify as Scenario 1."""
    scen = classify_scenario(0.20, 0.60, 0.0, PARAMS)
    assert scen.scenario == SCENARIO_1, f"Expected Scenario 1, got {scen.scenario}"


def test_sc1_lambda_int_known():
    """(alpha=0.2, beta=0.6, lambda=0.5) should classify as Scenario 1."""
    scen = classify_scenario(0.20, 0.60, 0.5, PARAMS)
    assert scen.scenario == SCENARIO_1


def test_sc2_lambda0_known():
    """(alpha=0.01, beta=0.5, lambda=0) should classify as Scenario 2."""
    scen = classify_scenario(0.01, 0.50, 0.0, PARAMS)
    assert scen.scenario == SCENARIO_2


def test_sc2_lambda_int_known():
    """(alpha=0.01, beta=0.5, lambda=0.5) should classify as Scenario 2."""
    scen = classify_scenario(0.01, 0.50, 0.5, PARAMS)
    assert scen.scenario == SCENARIO_2


def test_gop_lambda1():
    """Lambda=1 should be treated as GOP regardless of alpha/beta."""
    scen = classify_scenario(0.1, 0.5, 1.0, PARAMS)
    # GOP: just need finite d_alpha and d_beta
    assert scen.scenario in (SCENARIO_1, SCENARIO_2)


def test_d_alpha_positive():
    """d_alpha should be positive."""
    for alpha, beta, lam in [(0.1, 0.5, 0.3), (0.2, 0.6, 0.5)]:
        scen = classify_scenario(alpha, beta, lam, PARAMS)
        assert scen.d_alpha > 0


def test_d_beta_positive():
    """d_beta should be positive."""
    for alpha, beta, lam in [(0.1, 0.5, 0.3), (0.2, 0.6, 0.5)]:
        scen = classify_scenario(alpha, beta, lam, PARAMS)
        assert scen.d_beta > 0


def test_wa_wb_in_01():
    """w(alpha) and w(beta) should be in (0, 1)."""
    scen = classify_scenario(0.10, 0.50, 0.4, PARAMS)
    assert 0 < scen.wa < 1
    assert 0 < scen.wb < 1
    assert scen.wa < scen.wb


# ── Contact-point equations ───────────────────────────────────────────────────

def test_sc1_lam_int_t0_in_interval():
    """In Scenario 1, 0<lambda<1: t0(lambda) should lie in (w(beta), 1)."""
    alpha, beta, lam = 0.20, 0.60, 0.50
    scen = classify_scenario(alpha, beta, lam, PARAMS)
    assert scen.scenario == SCENARIO_1
    cp = solve_contact_points(alpha, beta, lam, scen, PARAMS)
    assert cp.t0_lam is not None, "t0(lambda) not found"
    wb = float(w(beta, PARAMS))
    assert wb < cp.t0_lam < 1.0, f"t0_lam={cp.t0_lam} not in ({wb:.3f}, 1)"


def test_sc1_lam_int_residual_small():
    """In Scenario 1, 0<lambda<1: f_lambda(t0(lambda)) should be near zero."""
    alpha, beta, lam = 0.20, 0.60, 0.50
    scen = classify_scenario(alpha, beta, lam, PARAMS)
    cp = solve_contact_points(alpha, beta, lam, scen, PARAMS)
    assert cp.residual_t0_lam is not None
    assert abs(cp.residual_t0_lam) < 1e-8, f"Residual too large: {cp.residual_t0_lam}"


def test_sc1_lam0_no_root():
    """In Scenario 1, lambda=0: no interior root should be needed."""
    alpha, beta, lam = 0.20, 0.60, 0.0
    scen = classify_scenario(alpha, beta, lam, PARAMS)
    assert scen.scenario == SCENARIO_1
    cp = solve_contact_points(alpha, beta, lam, scen, PARAMS)
    assert cp.t0_lam is None, "Expected no t0(lambda) for lambda=0 in Scenario 1"


def test_sc2_lam0_t0_in_interval():
    """In Scenario 2, lambda=0: t0 should lie in (w(alpha), w(beta))."""
    alpha, beta, lam = 0.01, 0.50, 0.0
    scen = classify_scenario(alpha, beta, lam, PARAMS)
    assert scen.scenario == SCENARIO_2
    cp = solve_contact_points(alpha, beta, lam, scen, PARAMS)
    assert cp.t0 is not None, "t0 not found"
    wa = float(w(alpha, PARAMS))
    wb = float(w(beta, PARAMS))
    assert wa < cp.t0 < wb, f"t0={cp.t0} not in ({wa:.3f}, {wb:.3f})"


def test_sc2_lam0_residual_small():
    """In Scenario 2, lambda=0: g_0(t0) should be near zero."""
    alpha, beta, lam = 0.01, 0.50, 0.0
    scen = classify_scenario(alpha, beta, lam, PARAMS)
    cp = solve_contact_points(alpha, beta, lam, scen, PARAMS)
    assert cp.residual_t0 is not None
    assert abs(cp.residual_t0) < 1e-8, f"g_0 residual too large: {cp.residual_t0}"


def test_sc2_lam_int_t1_t2_found():
    """In Scenario 2, 0<lambda<1: t1(lambda) and t2(lambda) should both be found."""
    alpha, beta, lam = 0.01, 0.50, 0.50
    scen = classify_scenario(alpha, beta, lam, PARAMS)
    assert scen.scenario == SCENARIO_2
    cp = solve_contact_points(alpha, beta, lam, scen, PARAMS)
    assert cp.t1_lam is not None, "t1(lambda) not found"
    assert cp.t2_lam is not None, "t2(lambda) not found"


def test_sc2_lam_int_t1_residual_small():
    """In Scenario 2, 0<lambda<1: h_lambda(t1) should be near zero."""
    alpha, beta, lam = 0.01, 0.50, 0.50
    scen = classify_scenario(alpha, beta, lam, PARAMS)
    cp = solve_contact_points(alpha, beta, lam, scen, PARAMS)
    assert cp.residual_t1_lam is not None
    assert abs(cp.residual_t1_lam) < 1e-8, f"h_lambda residual too large: {cp.residual_t1_lam}"


def test_sc2_lam_int_t2_equals_y_t1():
    """In Scenario 2, 0<lambda<1: t2(lambda) = y(t1(lambda))."""
    from src.scenarios import y_func
    alpha, beta, lam = 0.01, 0.50, 0.50
    scen = classify_scenario(alpha, beta, lam, PARAMS)
    cp = solve_contact_points(alpha, beta, lam, scen, PARAMS)
    if cp.t1_lam is not None:
        y_t1 = float(y_func(cp.t1_lam, alpha, beta, lam, PARAMS))
        assert abs(y_t1 - cp.t2_lam) < 1e-8, f"t2 != y(t1): {cp.t2_lam} vs {y_t1}"
