"""
Black-Scholes complete-market model with one risky asset and constant coefficients.

State-price density (SPD):
    xi_t = exp(-(r + 0.5*theta^2)*t - theta*W_t)

Terminal SPD distribution:
    xi_T ~ LogNormal  with
    G_xi(u)  = exp(-(r + 0.5*theta^2)*T + theta*sqrt(T)*Phi^{-1}(u))   [quantile]
    F_xi(xi) = Phi( (log(xi) + (r + 0.5*theta^2)*T) / (theta*sqrt(T)) ) [CDF]
    E[xi_T]  = exp(-r*T)

Transformed scale (closed form for Black-Scholes):
    w(s)     = Phi( Phi^{-1}(s) + theta*sqrt(T) )
    w_inv(s) = Phi( Phi^{-1}(s) - theta*sqrt(T) )

All formulas use scipy.stats.norm for Phi and Phi^{-1}.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.stats import norm

# Small epsilon to avoid boundary singularities (clip quantile arguments here).
EPS = 1e-10


@dataclass
class BSParams:
    """Parameters for the one-asset constant-coefficient Black-Scholes model."""
    x: float = 1.0      # Initial wealth
    T: float = 1.0      # Time horizon
    r: float = 0.05     # Risk-free rate
    sigma: float = 0.15 # Volatility of the risky asset
    theta: float = 0.4  # Market price of risk (= (mu - r) / sigma)

    @property
    def E_xi(self) -> float:
        """E[xi_T] = exp(-r*T)."""
        return np.exp(-self.r * self.T)


# ─── State-price density quantile and CDF ────────────────────────────────────

def G_xi(u: float | np.ndarray, params: BSParams) -> float | np.ndarray:
    """
    Quantile (inverse CDF) of the terminal SPD xi_T.

    G_xi(u) = exp(-(r + 0.5*theta^2)*T + theta*sqrt(T)*Phi^{-1}(u))

    Parameters
    ----------
    u       : probability level in (0, 1)
    params  : BSParams instance
    """
    u = np.clip(u, EPS, 1 - EPS)
    mu_xi = -(params.r + 0.5 * params.theta**2) * params.T
    sig_xi = params.theta * np.sqrt(params.T)
    return np.exp(mu_xi + sig_xi * norm.ppf(u))


def F_xi(xi: float | np.ndarray, params: BSParams) -> float | np.ndarray:
    """
    CDF of the terminal SPD xi_T evaluated at xi.

    F_xi(xi) = Phi( (log(xi) + (r + 0.5*theta^2)*T) / (theta*sqrt(T)) )

    Parameters
    ----------
    xi      : positive real value(s)
    params  : BSParams instance
    """
    mu_xi = -(params.r + 0.5 * params.theta**2) * params.T
    sig_xi = params.theta * np.sqrt(params.T)
    return norm.cdf((np.log(xi) - mu_xi) / sig_xi)


# ─── Transformed scale w and its inverse ─────────────────────────────────────

def w(s: float | np.ndarray, params: BSParams) -> float | np.ndarray:
    """
    Transformed quantile scale.

    w(s) = Phi( Phi^{-1}(s) + theta*sqrt(T) )

    Derivation: w(s) = int_0^s G_xi(1-u) du / E[xi_T]
    Closed form holds for the Black-Scholes model.

    Parameters
    ----------
    s       : value in (0, 1)
    params  : BSParams instance
    """
    s = np.clip(s, EPS, 1 - EPS)
    return norm.cdf(norm.ppf(s) + params.theta * np.sqrt(params.T))


def w_inv(s: float | np.ndarray, params: BSParams) -> float | np.ndarray:
    """
    Inverse of the transformed scale.

    w_inv(s) = Phi( Phi^{-1}(s) - theta*sqrt(T) )

    Parameters
    ----------
    s       : value in (0, 1)
    params  : BSParams instance
    """
    s = np.clip(s, EPS, 1 - EPS)
    return norm.cdf(norm.ppf(s) - params.theta * np.sqrt(params.T))


# ─── PDF of xi_T ─────────────────────────────────────────────────────────────

def pdf_xi(xi: float | np.ndarray, params: BSParams) -> float | np.ndarray:
    """
    PDF of the log-normal terminal SPD xi_T.

    f_xi(xi) = (1 / (xi * theta * sqrt(T))) * phi( (log(xi) + (r+0.5*theta^2)*T)
                                                      / (theta*sqrt(T)) )

    Parameters
    ----------
    xi      : positive real value(s)
    params  : BSParams instance
    """
    mu_xi = -(params.r + 0.5 * params.theta**2) * params.T
    sig_xi = params.theta * np.sqrt(params.T)
    z = (np.log(xi) - mu_xi) / sig_xi
    return norm.pdf(z) / (xi * sig_xi)
