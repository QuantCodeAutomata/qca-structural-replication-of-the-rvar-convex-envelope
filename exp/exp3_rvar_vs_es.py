"""
Experiment 3: RVaR versus ES comparison and VaR-limit validation.

1. Compares RVaR (lambda=0.8, alpha=0.2, beta=0.6) vs ES (lambda=0.8, alpha=0, beta=0.6).
2. Validates RVaR → ES as alpha → 0 (fixed beta=0.6, lambda=0.8).
3. Validates RVaR → VaR as beta → alpha (fixed alpha=0.1, lambda=0.8).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from src.model import BSParams, G_xi, EPS
from src.terminal_wealth import solve_rvar, terminal_wealth, budget_error
from src.diagnostics import full_diagnostics


PARAMS = BSParams(x=1.0, T=1.0, r=0.05, sigma=0.15, theta=0.4)

# Explicit Figure 4 parameters
LAM_FIG4 = 0.8
ALPHA_RVAR = 0.2
ALPHA_ES = 0.0
BETA_FIG4 = 0.6

N_QUAD = 20_000
N_XI = 3000


def build_xi_grid(params: BSParams, q_lo=0.001, q_hi=0.999, n=N_XI) -> np.ndarray:
    """Build evaluation grid for xi_T from quantiles."""
    q = np.linspace(q_lo, q_hi, n)
    return G_xi(q, params)


# ── Part 1: RVaR vs ES explicit comparison ────────────────────────────────────

def compare_rvar_es(output_dir: str) -> pd.DataFrame:
    """
    Compare RVaR (alpha=0.2, beta=0.6, lam=0.8) vs ES (alpha=0, beta=0.6, lam=0.8).
    Produces an overlay plot and comparison table.
    """
    print("\n--- Part 1: RVaR vs ES (Figure 4 parameters) ---")
    sol_rvar = solve_rvar(ALPHA_RVAR, BETA_FIG4, LAM_FIG4, PARAMS)
    sol_es = solve_rvar(ALPHA_ES, BETA_FIG4, LAM_FIG4, PARAMS)

    xi_grid = build_xi_grid(PARAMS)

    XT_rvar = terminal_wealth(xi_grid, ALPHA_RVAR, BETA_FIG4, LAM_FIG4,
                              sol_rvar.scen, sol_rvar.thr, PARAMS)
    XT_es = terminal_wealth(xi_grid, ALPHA_ES, BETA_FIG4, LAM_FIG4,
                            sol_es.scen, sol_es.thr, PARAMS)

    be_rvar = budget_error(ALPHA_RVAR, BETA_FIG4, LAM_FIG4, sol_rvar.scen, sol_rvar.thr, PARAMS, N_QUAD)
    be_es = budget_error(ALPHA_ES, BETA_FIG4, LAM_FIG4, sol_es.scen, sol_es.thr, PARAMS, N_QUAD)

    print(f"  RVaR:  Scenario {sol_rvar.scen.scenario}, budget err={be_rvar:.2e}")
    print(f"  ES:    Scenario {sol_es.scen.scenario},  budget err={be_es:.2e}")

    # Plot
    fig, ax = plt.subplots(figsize=(9, 5))

    clip_max = np.nanpercentile(np.concatenate([XT_rvar, XT_es]), 99)
    XT_rvar_p = np.clip(XT_rvar, 0, clip_max * 1.1)
    XT_es_p = np.clip(XT_es, 0, clip_max * 1.1)

    ax.plot(xi_grid, XT_rvar_p, color="steelblue", lw=2.0,
            label=f"RVaR (α={ALPHA_RVAR}, β={BETA_FIG4}, λ={LAM_FIG4})")
    ax.plot(xi_grid, XT_es_p, color="firebrick", lw=2.0, ls="--",
            label=f"ES = RVaR(α=0, β={BETA_FIG4}, λ={LAM_FIG4})")

    # Threshold lines for RVaR
    thr_r = sol_rvar.thr
    thr_e = sol_es.thr
    for xi_val, col, lbl in [
        (thr_r.xi_1_alpha, "steelblue", r"RVaR $\xi_{1-\alpha}$"),
        (thr_e.xi_1_alpha, "firebrick", r"ES $\xi_{1-0}=+\infty$"),
    ]:
        if xi_val is not None and xi_val < xi_grid[-1] * 2:
            ax.axvline(xi_val, color=col, ls=":", lw=0.8, alpha=0.7, label=lbl)

    ax.set_title(
        "Figure 4 Reconstruction: RVaR vs ES Terminal Wealth\n"
        f"(λ={LAM_FIG4}, β={BETA_FIG4}; RVaR α={ALPHA_RVAR} vs ES α=0)",
        fontsize=11,
    )
    ax.set_xlabel(r"$\xi_T$", fontsize=10)
    ax.set_ylabel(r"$X_T^*(\xi_T)$", fontsize=10)
    ax.legend(fontsize=8)
    ax.set_xlim(xi_grid[0], xi_grid[-1])
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "exp3_rvar_vs_es.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: exp3_rvar_vs_es.png")

    comparison = pd.DataFrame({
        "model": ["RVaR", "ES"],
        "alpha": [ALPHA_RVAR, ALPHA_ES],
        "beta": [BETA_FIG4, BETA_FIG4],
        "lambda": [LAM_FIG4, LAM_FIG4],
        "scenario": [sol_rvar.scen.scenario, sol_es.scen.scenario],
        "xi_1_alpha": [f"{thr_r.xi_1_alpha:.4f}", "∞"],
        "budget_error": [f"{be_rvar:.2e}", f"{be_es:.2e}"],
    })
    return comparison


# ── Part 2: RVaR → ES convergence ────────────────────────────────────────────

def rvar_to_es_convergence(output_dir: str) -> pd.DataFrame:
    """
    Convergence of RVaR to ES as alpha → 0 with beta=0.6, lam=0.8 fixed.
    Tracks sup-norm distance on xi_grid, contact-point differences, budget error.
    """
    print("\n--- Part 2: RVaR → ES convergence (alpha → 0) ---")

    beta_fix = BETA_FIG4
    lam_fix = LAM_FIG4
    alpha_seq = [0.10, 0.05, 0.02, 0.01, 0.005, 0.001, 1e-4]

    xi_grid = build_xi_grid(PARAMS)

    sol_es = solve_rvar(0.0, beta_fix, lam_fix, PARAMS)
    XT_es = terminal_wealth(xi_grid, 0.0, beta_fix, lam_fix,
                            sol_es.scen, sol_es.thr, PARAMS)

    rows = []
    for al in alpha_seq:
        sol = solve_rvar(al, beta_fix, lam_fix, PARAMS)
        XT = terminal_wealth(xi_grid, al, beta_fix, lam_fix, sol.scen, sol.thr, PARAMS)
        sup_norm = float(np.max(np.abs(XT - XT_es)))
        be = budget_error(al, beta_fix, lam_fix, sol.scen, sol.thr, PARAMS, N_QUAD)
        rows.append({
            "alpha": al, "scenario": sol.scen.scenario,
            "sup_norm_vs_ES": f"{sup_norm:.4f}",
            "budget_error": f"{be:.2e}",
            "xi_1_alpha": f"{sol.thr.xi_1_alpha:.4f}",
        })
        print(f"  alpha={al:.4f}: Sc={sol.scen.scenario}, "
              f"sup_norm={sup_norm:.4f}, budget_err={be:.2e}")

    df = pd.DataFrame(rows)

    # Convergence plot
    alphas = [r["alpha"] for r in rows]
    norms = [float(r["sup_norm_vs_ES"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(alphas, norms, "o-", color="steelblue", lw=2)
    ax.set_xlabel(r"$\alpha$", fontsize=10)
    ax.set_ylabel(r"$\|\|X_T^{RVaR} - X_T^{ES}\|_\infty$", fontsize=10)
    ax.set_title("Convergence of RVaR → ES as α → 0\n"
                 f"(β={beta_fix}, λ={lam_fix})", fontsize=10)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "exp3_rvar_es_convergence.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: exp3_rvar_es_convergence.png")

    return df


# ── Part 3: RVaR → VaR as beta → alpha ───────────────────────────────────────

def rvar_to_var_convergence(output_dir: str) -> pd.DataFrame:
    """
    Convergence of RVaR to VaR as beta → alpha with alpha=0.1, lam=0.8 fixed.
    """
    print("\n--- Part 3: RVaR → VaR convergence (beta → alpha) ---")

    alpha_fix = 0.10
    lam_fix = LAM_FIG4
    eps_seq = [0.20, 0.10, 0.05, 0.02, 0.01, 0.005, 0.001]

    xi_grid = build_xi_grid(PARAMS)

    rows = []
    prev_XT = None
    for eps in eps_seq:
        beta = alpha_fix + eps
        if beta > 1.0:
            continue
        sol = solve_rvar(alpha_fix, beta, lam_fix, PARAMS)
        XT = terminal_wealth(xi_grid, alpha_fix, beta, lam_fix, sol.scen, sol.thr, PARAMS)
        be = budget_error(alpha_fix, beta, lam_fix, sol.scen, sol.thr, PARAMS, N_QUAD)

        delta_to_prev = float(np.max(np.abs(XT - prev_XT))) if prev_XT is not None else np.nan
        rows.append({
            "eps (beta-alpha)": eps,
            "beta": beta,
            "scenario": sol.scen.scenario,
            "sup_norm_vs_prev": f"{delta_to_prev:.4f}" if np.isfinite(delta_to_prev) else "—",
            "budget_error": f"{be:.2e}",
        })
        delta_str = f"{delta_to_prev:.4f}" if np.isfinite(delta_to_prev) else "nan"
        print(f"  eps={eps:.4f}, beta={beta:.4f}: Sc={sol.scen.scenario}, "
              f"delta_to_prev={delta_str}, budget_err={be:.2e}")
        prev_XT = XT

    df = pd.DataFrame(rows)

    # Convergence plot
    epsilons = [r["eps (beta-alpha)"] for r in rows]
    sup_norms = []
    for r in rows:
        v = r["sup_norm_vs_prev"]
        sup_norms.append(float(v) if v != "—" else np.nan)

    fig, ax = plt.subplots(figsize=(7, 4))
    valid = [(e, s) for e, s in zip(epsilons[1:], sup_norms[1:]) if np.isfinite(s)]
    if valid:
        ex, sx = zip(*valid)
        if any(v > 0 for v in sx):
            ax.loglog(ex, sx, "s-", color="firebrick", lw=2)
        else:
            ax.plot(ex, sx, "s-", color="firebrick", lw=2)
    ax.set_xlabel(r"$\varepsilon = \beta - \alpha$", fontsize=10)
    ax.set_ylabel(r"$\|X_T(\varepsilon) - X_T(\varepsilon_\mathrm{prev})\|_\infty$", fontsize=10)
    ax.set_title(f"Convergence of RVaR → VaR as β→α\n"
                 f"(α={alpha_fix}, λ={lam_fix})", fontsize=10)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "exp3_rvar_var_convergence.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: exp3_rvar_var_convergence.png")

    return df


def main() -> None:
    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "results")
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "="*70)
    print("  EXP 3: RVaR vs ES Comparison and VaR-Limit Validation")
    print("="*70)

    df_compare = compare_rvar_es(output_dir)
    df_es_conv = rvar_to_es_convergence(output_dir)
    df_var_conv = rvar_to_var_convergence(output_dir)

    # Save tables
    df_compare.to_csv(os.path.join(output_dir, "exp3_comparison_table.csv"), index=False)
    df_es_conv.to_csv(os.path.join(output_dir, "exp3_es_convergence.csv"), index=False)
    df_var_conv.to_csv(os.path.join(output_dir, "exp3_var_convergence.csv"), index=False)

    print("\n  Comparison table:")
    print(df_compare.to_string(index=False))
    print("\n  ES convergence table:")
    print(df_es_conv.to_string(index=False))
    print("\n  VaR convergence table:")
    print(df_var_conv.to_string(index=False))


if __name__ == "__main__":
    main()
