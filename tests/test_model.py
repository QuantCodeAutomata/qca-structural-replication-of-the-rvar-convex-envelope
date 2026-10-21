"""
Tests for src/model.py — Black-Scholes SPD formulas.
"""

import numpy as np
import pytest

from src.model import BSParams, G_xi, F_xi, w, w_inv, pdf_xi, EPS

PARAMS = BSParams(x=1.0, T=1.0, r=0.05, sigma=0.15, theta=0.4)


# ── G_xi and F_xi ─────────────────────────────────────────────────────────────

def test_G_xi_median():
    """G_xi(0.5) is the median of xi_T; F_xi(G_xi(0.5)) should equal 0.5."""
    g_half = G_xi(0.5, PARAMS)
    f_g = F_xi(g_half, PARAMS)
    assert abs(f_g - 0.5) < 1e-10


def test_G_xi_F_xi_inverse():
    """G_xi and F_xi are inverses on (0, 1)."""
    for u in [0.05, 0.25, 0.5, 0.75, 0.95]:
        g = G_xi(u, PARAMS)
        assert abs(F_xi(g, PARAMS) - u) < 1e-10, f"Inverse check failed at u={u}"


def test_G_xi_increasing():
    """G_xi must be increasing in u (quantile property)."""
    u_grid = np.linspace(0.01, 0.99, 200)
    g_vals = G_xi(u_grid, PARAMS)
    assert np.all(np.diff(g_vals) > 0), "G_xi is not strictly increasing"


def test_E_xi():
    """Numerical E[xi_T] via quantile integration should equal exp(-rT)."""
    u_grid = np.linspace(EPS, 1 - EPS, 50_000)
    g_vals = G_xi(u_grid, PARAMS)
    E_numerical = np.trapz(g_vals, u_grid)
    assert abs(E_numerical - PARAMS.E_xi) < 1e-4, f"E[xi_T] mismatch: {E_numerical} vs {PARAMS.E_xi}"


def test_G_xi_positive():
    """G_xi must be positive for all u in (0, 1)."""
    u_grid = np.linspace(0.001, 0.999, 200)
    g_vals = G_xi(u_grid, PARAMS)
    assert np.all(g_vals > 0), "G_xi returned non-positive values"


def test_F_xi_range():
    """F_xi output must be in [0, 1]."""
    xi_vals = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    f_vals = F_xi(xi_vals, PARAMS)
    assert np.all(f_vals >= 0) and np.all(f_vals <= 1), "F_xi out of [0,1]"


def test_pdf_xi_integrates_to_1():
    """Numerical integral of PDF over [0.001 quantile, 0.999 quantile] is close to 1."""
    u_grid = np.linspace(0.001, 0.999, 50_000)
    xi_grid = G_xi(u_grid, PARAMS)
    pdf_vals = pdf_xi(xi_grid, PARAMS)
    # Integral via change of variables: sum pdf(xi) * dxi ≈ 1
    dxi = np.diff(xi_grid)
    integral = np.sum(0.5 * (pdf_vals[:-1] + pdf_vals[1:]) * dxi)
    assert abs(integral - 1.0) < 0.01, f"PDF integral = {integral} (should be ~1)"


# ── w and w_inv ───────────────────────────────────────────────────────────────

def test_w_increasing():
    """w(s) must be strictly increasing."""
    s_grid = np.linspace(0.01, 0.99, 200)
    w_vals = w(s_grid, PARAMS)
    assert np.all(np.diff(w_vals) > 0), "w is not strictly increasing"


def test_w_inv_increasing():
    """w_inv(s) must be strictly increasing."""
    s_grid = np.linspace(0.01, 0.99, 200)
    wi_vals = w_inv(s_grid, PARAMS)
    assert np.all(np.diff(wi_vals) > 0), "w_inv is not strictly increasing"


def test_w_w_inv_inverse():
    """w(w_inv(s)) should equal s and w_inv(w(s)) should equal s."""
    for s in [0.1, 0.3, 0.5, 0.7, 0.9]:
        assert abs(float(w(float(w_inv(s, PARAMS)), PARAMS)) - s) < 1e-10
        assert abs(float(w_inv(float(w(s, PARAMS)), PARAMS)) - s) < 1e-10


def test_w_range():
    """w(s) must be in (0, 1)."""
    s_grid = np.linspace(EPS, 1 - EPS, 200)
    w_vals = w(s_grid, PARAMS)
    assert np.all(w_vals > 0) and np.all(w_vals < 1), "w out of (0, 1)"


def test_w_symmetry():
    """w_inv(1-s) = 1 - w(s)."""
    for s in [0.1, 0.3, 0.5, 0.7, 0.9]:
        lhs = float(w_inv(1 - s, PARAMS))
        rhs = 1.0 - float(w(s, PARAMS))
        assert abs(lhs - rhs) < 1e-10, f"Symmetry failed at s={s}: {lhs} vs {rhs}"


def test_E_xi_via_w():
    """Verify E[xi_T] = exp(-rT) using the w-scale integral identity."""
    # E[xi_T] = integral_0^1 G_xi(1-u) du  (by definition of w(1)=1)
    u_grid = np.linspace(EPS, 1 - EPS, 50_000)
    g_1mu = G_xi(1.0 - u_grid, PARAMS)
    integral = np.trapz(g_1mu, u_grid)
    assert abs(integral - PARAMS.E_xi) < 1e-4
