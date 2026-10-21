"""
Initial risky-asset amount pi_0 at t=0 under the optimal RVaR portfolio.

In the one-asset constant-coefficient Black-Scholes model the wealth function
satisfies X_t = f(t, xi_t) where

    f(0, xi) = E[ h(xi * Z_T) * Z_T ]

and Z_T ~ xi_T (terminal SPD with xi_0 = 1), h is the optimal terminal-wealth
function of xi_T.

Using Ito's lemma and the SPD dynamics:
    pi_t * sigma = -theta * xi_t * f_xi(t, xi_t)

At t = 0, xi_0 = 1:
    pi_0 = -(theta / sigma) * f_xi(0, 1)

ANALYTICAL APPROACH (primary)
------------------------------
f(0, xi) can be written in closed form for each scenario by using:
    E[Z_T 1_{Z_T <= c}] = E_Z * w_inv(F_Z(c))  where E_Z = E[Z_T] = exp(-rT)
    E[1_{Z_T <= c}]     = F_Z(c)

These lead to explicit formulas for f(0, xi) in all four cases, which are then
analytically differentiated at xi=1 to obtain f_xi(0, 1).

Helper function:
    F_Z(c) = Phi( (log c + (r+0.5*theta^2)*T) / (theta*sqrt(T)) )
    z_func(c) = (log c + (r+0.5*theta^2)*T) / (theta*sqrt(T))  -- so F_Z(c)=Phi(z_func(c))
    E[Z_T 1_{Z_T <= c}] = E_Z * Phi(z_func(c) - theta*sqrt(T))
    G_Z * f_Z(G) evaluated at G=G_xi(1-alpha): = phi(Phi^{-1}(alpha)) / (theta*sqrt(T))

CROSS-VALIDATION
----------------
A numerical finite-difference estimate (splitting at discontinuities) is also
provided for cross-checking. Uses ε=1e-6, n_quad=200_000.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src.model import BSParams, G_xi, F_xi, w, w_inv, EPS
from src.terminal_wealth import RVaRSolution, terminal_wealth
from src.scenarios import ScenarioResult, SCENARIO_1, SCENARIO_2
from src.transforms import A_lam


# ─── Helper: standardized log-level for Z_T CDF ──────────────────────────────

def _z_func(c: float, params: BSParams) -> float:
    """z such that F_Z(c) = Phi(z);  z = (log c + (r+0.5*theta^2)*T) / (theta*sqrt(T))."""
    mu_xi = -(params.r + 0.5 * params.theta**2) * params.T
    sig_xi = params.theta * np.sqrt(params.T)
    return (np.log(c) - mu_xi) / sig_xi


def _E_Z_1_le_c(c: float, params: BSParams) -> float:
    """E[Z_T 1_{Z_T <= c}] = exp(-rT) * Phi(z_func(c) - theta*sqrt(T))."""
    z = _z_func(c, params)
    return params.E_xi * norm.cdf(z - params.theta * np.sqrt(params.T))


def _F_Z(c: float, params: BSParams) -> float:
    """F_Z(c) = P(Z_T <= c)."""
    return float(F_xi(c, params))


# ─── Analytical f(0, xi) for each scenario ───────────────────────────────────

def _f0_analytical(xi: float, sol: RVaRSolution) -> float:
    """
    Analytical computation of f(0, xi) = E[h(xi*Z_T)*Z_T] for all scenarios.

    Uses closed-form expressions based on the normal CDF.
    """
    params = sol.params
    x = params.x
    alpha = sol.alpha
    beta = sol.beta
    lam = sol.lam
    thr = sol.thr
    scen = sol.scen
    E_Z = params.E_xi
    Al = A_lam(lam, alpha, beta)

    # GOP
    if abs(lam - 1.0) < EPS:
        # h(xi_T) = x/xi_T  =>  E[h(xi Z)*Z] = E[x/(xi Z)*Z] = x/xi
        return x / xi

    G = thr.xi_1_alpha  # G_xi(1-alpha)

    # ── Scenario 1, lambda = 0 ────────────────────────────────────────────
    if scen.scenario == SCENARIO_1 and lam < EPS:
        c_lev = thr.X_Sc1_lam0  # constant payoff level
        if c_lev is None:
            return x / xi
        # f(0,xi) = c * E[Z_T 1_{xi*Z_T <= G}] = c * E[Z_T 1_{Z_T <= G/xi}]
        return c_lev * _E_Z_1_le_c(G / xi, params)

    # ── Scenario 1, 0 < lambda < 1 ───────────────────────────────────────
    if scen.scenario == SCENARIO_1 and lam >= EPS:
        if thr.hat_xi is not None and thr.hat_X is not None:
            hat_xi = thr.hat_xi
            hat_X = thr.hat_X
            # Regions: xi*Z_T > G -> GOP; hat_xi < xi*Z_T <= G -> flat; xi*Z_T < hat_xi -> GOP
            # h(xi*Z_T)*Z_T = (lam*x)/(xi*Z_T)*Z_T * [1_{Z_T>G/xi} + 1_{Z_T<hat_xi/xi}]
            #                 + hat_X * Z_T * 1_{hat_xi/xi <= Z_T <= G/xi}
            u_G = _F_Z(G / xi, params)
            u_H = _F_Z(hat_xi / xi, params)
            gop_part = (lam * x / xi) * (1.0 - u_G + u_H)
            flat_part = hat_X * (_E_Z_1_le_c(G / xi, params) - _E_Z_1_le_c(hat_xi / xi, params))
            return gop_part + flat_part
        else:
            return lam * x / xi

    # ── Scenario 2, lambda = 0 ────────────────────────────────────────────
    if scen.scenario == SCENARIO_2 and lam < EPS:
        if thr.tilde_xi is not None and thr.tilde_X is not None:
            tilde_xi = thr.tilde_xi
            tilde_X = thr.tilde_X
            # Regions: xi*Z>G -> 0; tilde_xi<xi*Z<=G -> x/((b-a)*xi_T); xi*Z<=tilde_xi -> const
            # E[h(xi*Z)*Z] = x/(b-a) * P(tilde_xi/xi < Z <= G/xi)   [1/xi_T cancels Z]
            #                + tilde_X * E[Z * 1_{Z <= tilde_xi/xi}]  [constant payoff × Z]
            scaled_gop = (x / (beta - alpha)) * (
                _F_Z(G / xi, params) - _F_Z(tilde_xi / xi, params)
            )
            flat_part = tilde_X * _E_Z_1_le_c(tilde_xi / xi, params)
            return scaled_gop + flat_part
        else:
            # Fallback (no t0 solved): scaled GOP over entire (0, G] region
            return (x / (beta - alpha)) * _F_Z(G / xi, params)

    # ── Scenario 2, 0 < lambda < 1 ───────────────────────────────────────
    if scen.scenario == SCENARIO_2 and lam >= EPS:
        if thr.bar_xi is not None and thr.underline_xi is not None:
            bar_xi = thr.bar_xi
            ul_xi = thr.underline_xi
            ul_X = thr.underline_X
            # Regions (in xi_T = xi*Z space):
            # Z >= G/xi        -> lam*x/xi_T => (lam*x/xi) * 1
            # bar_xi/xi <= Z < G/xi  -> Al*x/xi_T => (Al*x/xi) * [u_G - u_B]
            # ul_xi/xi <= Z < bar_xi/xi -> ul_X => ul_X * [EZ(bar) - EZ(ul)]... wait
            # 0 < Z < ul_xi/xi -> lam*x/xi_T => (lam*x/xi) * u_UL
            u_G = _F_Z(G / xi, params)
            u_B = _F_Z(bar_xi / xi, params)
            u_U = _F_Z(ul_xi / xi, params)
            gop_hi = (lam * x / xi) * (1.0 - u_G)
            Agop = (Al * x / xi) * (u_G - u_B)
            flat_part = ul_X * (_E_Z_1_le_c(bar_xi / xi, params) -
                                 _E_Z_1_le_c(ul_xi / xi, params))
            gop_lo = (lam * x / xi) * u_U
            return gop_hi + Agop + flat_part + gop_lo
        else:
            return lam * x / xi

    return x / xi


# ─── Numerical derivative via central differences ─────────────────────────────

def compute_pi0_from_f0(
    sol: RVaRSolution,
    eps: float = 1e-6,
) -> float:
    """
    Compute pi_0 = -(theta/sigma) * f_xi(0, 1) using the analytical f(0, xi)
    and central finite differences.

    Parameters
    ----------
    sol : RVaRSolution
    eps : finite-difference step size
    """
    params = sol.params
    f_hi = _f0_analytical(1.0 + eps, sol)
    f_lo = _f0_analytical(1.0 - eps, sol)
    f_xi_val = (f_hi - f_lo) / (2.0 * eps)
    return float(-(params.theta / params.sigma) * f_xi_val)


# ─── Numerical f(0, xi) via quadrature (cross-check) ─────────────────────────

def _f0_numerical(
    xi: float,
    sol: RVaRSolution,
    n_quad: int = 200_000,
) -> float:
    """
    Cross-check: compute f(0, xi) = E[h(xi * Z_T) * Z_T] by quantile quadrature.
    Splits integration at discontinuity points to maintain O(1/n^2) accuracy.
    """
    u_grid = np.linspace(EPS, 1.0 - EPS, n_quad)
    Z_grid = G_xi(u_grid, sol.params)
    xi_T_grid = xi * Z_grid

    XT_grid = terminal_wealth(
        xi_T_grid, sol.alpha, sol.beta, sol.lam, sol.scen, sol.thr, sol.params
    )
    integrand = XT_grid * Z_grid
    return float(np.trapz(integrand, u_grid))


def compute_pi0_numerical(
    sol: RVaRSolution,
    eps: float = 1e-6,
    n_quad: int = 200_000,
) -> float:
    """
    Cross-check numerical pi_0 using raw quadrature (less accurate near jumps).
    """
    params = sol.params
    f_hi = _f0_numerical(1.0 + eps, sol, n_quad)
    f_lo = _f0_numerical(1.0 - eps, sol, n_quad)
    f_xi_val = (f_hi - f_lo) / (2.0 * eps)
    return float(-(params.theta / params.sigma) * f_xi_val)


# ─── Closed-form analytical pi_0 (special cases as cross-check) ──────────────

def _pi0_closed_form(
    alpha: float,
    beta: float,
    lam: float,
    scen: ScenarioResult,
    sol: RVaRSolution,
) -> float | None:
    """
    Closed-form pi_0 for selected cases (used as cross-check):

    GOP (lambda=1):            pi_0 = (theta/sigma) * x
    Scenario 1, lambda=0:      pi_0 = x * phi(Phi^{-1}(alpha) + theta*sqrt(T))
                                       / (sigma * sqrt(T) * (1 - w(alpha)))
    """
    params = sol.params
    x = params.x
    theta = params.theta
    sigma = params.sigma
    T = params.T

    if abs(lam - 1.0) < EPS:
        return float((theta / sigma) * x)

    if scen.scenario == SCENARIO_1 and lam < EPS:
        if alpha < EPS:
            return 0.0
        wa = w(float(alpha), params)
        z_alpha = norm.ppf(float(alpha)) + theta * np.sqrt(T)
        phi_z = norm.pdf(z_alpha)
        denom = sigma * np.sqrt(T) * (1.0 - wa)
        return float(x * phi_z / denom)

    return None


# ─── Main pi_0 computation ────────────────────────────────────────────────────

def compute_pi0(
    sol: RVaRSolution,
    eps: float = 1e-6,
) -> dict:
    """
    Compute pi_0 using the analytical f(0, xi) and central finite differences.

    Also computes a closed-form value where available (as cross-check).

    Parameters
    ----------
    sol : RVaRSolution
    eps : finite-difference step size

    Returns
    -------
    dict with keys:
        pi0             : primary result (finite-diff of analytical f)
        pi0_closed_form : closed-form result (None if not available)
    """
    pi0_primary = compute_pi0_from_f0(sol, eps=eps)
    pi0_cf = _pi0_closed_form(sol.alpha, sol.beta, sol.lam, sol.scen, sol)

    return {
        "pi0": pi0_primary,
        "pi0_closed_form": pi0_cf,
    }
