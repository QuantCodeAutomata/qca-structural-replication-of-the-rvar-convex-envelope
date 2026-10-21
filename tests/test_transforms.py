"""
Tests for src/transforms.py — varphi_lambda and related functions.
"""

import numpy as np
import pytest

from src.model import BSParams, w, w_inv, EPS
from src.transforms import varphi_lambda, dvarphi_ds, A_lam

PARAMS = BSParams(x=1.0, T=1.0, r=0.05, sigma=0.15, theta=0.4)


# ── A_lam ─────────────────────────────────────────────────────────────────────

def test_A_lam_formula():
    """A_lam = lambda + (1-lambda)/(beta-alpha)."""
    alpha, beta, lam = 0.2, 0.6, 0.5
    expected = lam + (1 - lam) / (beta - alpha)
    assert abs(A_lam(lam, alpha, beta) - expected) < 1e-12


def test_A_lam_lam0():
    """For lambda=0, A_lam = 1/(beta-alpha)."""
    alpha, beta = 0.1, 0.6
    assert abs(A_lam(0.0, alpha, beta) - 1.0 / (beta - alpha)) < 1e-12


def test_A_lam_lam1():
    """For lambda=1, A_lam = 1."""
    assert abs(A_lam(1.0, 0.1, 0.6) - 1.0) < 1e-12


# ── varphi_lambda piecewise structure ────────────────────────────────────────

def test_varphi_three_pieces():
    """varphi_lambda should be smooth within each of the three pieces."""
    alpha, beta, lam = 0.2, 0.6, 0.5
    wa = float(w(alpha, PARAMS))
    wb = float(w(beta, PARAMS))

    # Sample in each piece
    s1 = wa / 2  # in [0, w(alpha)]
    s2 = (wa + wb) / 2  # in (w(alpha), w(beta)]
    s3 = (wb + 1.0) / 2  # in (w(beta), 1]

    phi1 = float(varphi_lambda(s1, alpha, beta, lam, PARAMS))
    phi2 = float(varphi_lambda(s2, alpha, beta, lam, PARAMS))
    phi3 = float(varphi_lambda(s3, alpha, beta, lam, PARAMS))

    # All should be finite
    assert np.isfinite(phi1) and np.isfinite(phi2) and np.isfinite(phi3)


def test_varphi_continuity_at_wa():
    """varphi_lambda should be continuous at w(alpha)."""
    alpha, beta, lam = 0.2, 0.6, 0.5
    wa = float(w(alpha, PARAMS))
    eps_c = 1e-8

    phi_lo = float(varphi_lambda(wa - eps_c, alpha, beta, lam, PARAMS))
    phi_hi = float(varphi_lambda(wa + eps_c, alpha, beta, lam, PARAMS))
    assert abs(phi_lo - phi_hi) < 1e-4, f"Discontinuity at w(alpha): {phi_lo} vs {phi_hi}"


def test_varphi_continuity_at_wb():
    """varphi_lambda should be continuous at w(beta)."""
    alpha, beta, lam = 0.2, 0.6, 0.5
    wb = float(w(beta, PARAMS))
    eps_c = 1e-8

    phi_lo = float(varphi_lambda(wb - eps_c, alpha, beta, lam, PARAMS))
    phi_hi = float(varphi_lambda(wb + eps_c, alpha, beta, lam, PARAMS))
    assert abs(phi_lo - phi_hi) < 1e-4, f"Discontinuity at w(beta): {phi_lo} vs {phi_hi}"


def test_varphi_lam0_zero_below_wa():
    """For lambda=0, varphi_lambda(s) = 0 for s in [0, w(alpha)]."""
    alpha, beta, lam = 0.2, 0.6, 0.0
    wa = float(w(alpha, PARAMS))
    for s in [0.01, wa / 2, wa * 0.99]:
        phi = float(varphi_lambda(s, alpha, beta, lam, PARAMS))
        assert abs(phi) < 1e-10, f"phi({s}) = {phi} (should be 0)"


def test_varphi_lam1_equals_w_inv():
    """For lambda=1, varphi_lambda(s) = w_inv(s) everywhere."""
    alpha, beta, lam = 0.2, 0.6, 1.0
    for s in [0.1, 0.4, 0.8]:
        phi = float(varphi_lambda(s, alpha, beta, lam, PARAMS))
        wi = float(w_inv(s, PARAMS))
        assert abs(phi - wi) < 1e-10, f"phi({s}) = {phi} vs w_inv = {wi}"


def test_varphi_nonnegative():
    """varphi_lambda should be non-negative on (EPS, 1-EPS) for all valid params."""
    alpha, beta, lam = 0.1, 0.5, 0.5
    s_grid = np.linspace(EPS, 1 - EPS, 500)
    phi_vals = varphi_lambda(s_grid, alpha, beta, lam, PARAMS)
    assert np.all(phi_vals >= -1e-10), f"varphi has negative values: min={phi_vals.min()}"


def test_varphi_endpoint_at_1():
    """varphi_lambda(1-) should be close to 1 (since w_inv(1) = 1 and +/-(1-lambda) = 1)."""
    alpha, beta, lam = 0.2, 0.6, 0.5
    phi_near1 = float(varphi_lambda(1.0 - 1e-8, alpha, beta, lam, PARAMS))
    assert abs(phi_near1 - 1.0) < 1e-4, f"phi near 1 = {phi_near1}"


# ── Derivatives ───────────────────────────────────────────────────────────────

def test_dvarphi_positive_in_each_piece():
    """The derivative of varphi_lambda should be positive (it is non-decreasing in each piece)."""
    alpha, beta, lam = 0.2, 0.6, 0.5
    wa = float(w(alpha, PARAMS))
    wb = float(w(beta, PARAMS))

    # Sample in each piece (avoid boundaries)
    for s in [wa / 3, (wa + wb) / 2, (wb + 1.0) / 2]:
        d = float(dvarphi_ds(s, alpha, beta, lam, PARAMS))
        assert d > 0, f"dvarphi/ds <= 0 at s={s}: {d}"


def test_dvarphi_numerical_vs_analytical():
    """Analytical derivative should agree with central finite differences."""
    alpha, beta, lam = 0.15, 0.55, 0.4
    wa = float(w(alpha, PARAMS))
    wb = float(w(beta, PARAMS))
    eps_fd = 1e-7

    for s in [wa / 3, (wa + wb) / 2, (wb + 1.0) / 2]:
        d_anal = float(dvarphi_ds(s, alpha, beta, lam, PARAMS))
        d_num = (float(varphi_lambda(s + eps_fd, alpha, beta, lam, PARAMS)) -
                 float(varphi_lambda(s - eps_fd, alpha, beta, lam, PARAMS))) / (2 * eps_fd)
        assert abs(d_anal - d_num) < 1e-5, (
            f"Derivative mismatch at s={s}: analytical={d_anal}, numerical={d_num}"
        )
