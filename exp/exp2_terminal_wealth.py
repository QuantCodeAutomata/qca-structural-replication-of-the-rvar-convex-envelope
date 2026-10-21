"""
Experiment 2: Replication of RVaR optimal terminal-wealth structures.

Generates X_T(xi_T) plots for the four qualitative cases:
  - Scenario 1, lambda = 0
  - Scenario 1, 0 < lambda < 1
  - Scenario 2, lambda = 0
  - Scenario 2, 0 < lambda < 1

Verifies continuity at boundaries and validates the budget constraint.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd

from src.model import BSParams, G_xi, EPS
from src.terminal_wealth import solve_rvar, terminal_wealth, budget_error
from src.diagnostics import check_continuity, full_diagnostics


PARAMS = BSParams(x=1.0, T=1.0, r=0.05, sigma=0.15, theta=0.4)

CASES = {
    "Sc1_lam0":    dict(alpha=0.20, beta=0.60, lam=0.0,  label="Scen 1, λ=0"),
    "Sc1_lam_int": dict(alpha=0.20, beta=0.60, lam=0.5,  label="Scen 1, 0<λ<1"),
    "Sc2_lam0":    dict(alpha=0.01, beta=0.50, lam=0.0,  label="Scen 2, λ=0"),
    "Sc2_lam_int": dict(alpha=0.01, beta=0.50, lam=0.5,  label="Scen 2, 0<λ<1"),
}

N_QUAD = 20_000


def build_xi_grid(params: BSParams, q_lo: float = 0.001, q_hi: float = 0.999,
                  n: int = 3000) -> np.ndarray:
    """Build an xi_T evaluation grid from quantiles of xi_T."""
    q_grid = np.linspace(q_lo, q_hi, n)
    return G_xi(q_grid, params)


def run_case(name: str, alpha: float, beta: float, lam: float) -> dict:
    """Solve and compute terminal wealth profile for one case."""
    sol = solve_rvar(alpha, beta, lam, PARAMS)

    xi_grid = build_xi_grid(PARAMS)
    XT_grid = terminal_wealth(xi_grid, alpha, beta, lam, sol.scen, sol.thr, PARAMS)

    be = budget_error(alpha, beta, lam, sol.scen, sol.thr, PARAMS, n_quad=N_QUAD)
    cont = check_continuity(sol)

    print(f"\n{'='*60}")
    print(f"  Case: {name}  (α={alpha}, β={beta}, λ={lam})")
    print(f"  Scenario     : {sol.scen.scenario}")
    print(f"  Budget error : {be:.4e}")
    print(f"  Continuity   :", {k: f"{v:.2e}" for k, v in cont.items()})

    thr = sol.thr
    if thr.X_Sc1_lam0 is not None:
        print(f"  X_Sc1_lam0   : {thr.X_Sc1_lam0:.4f}")
    if thr.hat_X is not None:
        print(f"  hat_X        : {thr.hat_X:.4f}")
    if thr.tilde_X is not None:
        print(f"  tilde_X      : {thr.tilde_X:.4f}")
    if thr.underline_X is not None:
        print(f"  underline_X  : {thr.underline_X:.4f}")

    return {
        "name": name, "alpha": alpha, "beta": beta, "lam": lam,
        "sol": sol, "xi_grid": xi_grid, "XT_grid": XT_grid,
        "budget_error": be, "continuity": cont,
    }


def _add_region_labels(ax, sol, xi_grid, XT_grid, lam, alpha, beta):
    """Add vertical threshold lines and region annotations to a payoff plot."""
    thr = sol.thr
    y_max = float(np.nanpercentile(XT_grid, 98))

    def vline(xi_val, color, label):
        if xi_val is not None and np.isfinite(xi_val):
            ax.axvline(xi_val, color=color, ls="--", lw=0.9, alpha=0.7)
            ax.text(xi_val, y_max * 0.95, label, rotation=90,
                    fontsize=7, color=color, ha="right", va="top")

    vline(thr.xi_1_alpha, "navy", r"$\xi_{1-\alpha}$")
    vline(thr.hat_xi, "green", r"$\hat{\xi}$")
    vline(thr.tilde_xi, "purple", r"$\tilde{\xi}$")
    vline(thr.bar_xi, "darkorange", r"$\bar{\xi}$")
    vline(thr.underline_xi, "red", r"$\underline{\xi}$")


def plot_all_cases(results: list[dict], output_dir: str) -> None:
    """2×2 grid of terminal-wealth profiles."""
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.32)

    case_keys = list(CASES.keys())
    for idx, key in enumerate(case_keys):
        res = next(r for r in results if r["name"] == key)
        ax = fig.add_subplot(gs[idx // 2, idx % 2])

        xi = res["xi_grid"]
        XT = res["XT_grid"]
        sol = res["sol"]

        # Clip for display (GOP tails can be very large)
        clip_max = np.nanpercentile(XT[XT > 0], 99.5) if np.any(XT > 0) else 5.0
        XT_plot = np.clip(XT, 0, clip_max * 1.05)

        ax.plot(xi, XT_plot, color="steelblue", lw=1.6)
        _add_region_labels(ax, sol, xi, XT_plot, res["lam"], res["alpha"], res["beta"])

        ax.set_title(CASES[key]["label"] +
                     f"\nScenario {sol.scen.scenario}  |  budget err={res['budget_error']:.1e}",
                     fontsize=9)
        ax.set_xlabel(r"$\xi_T$", fontsize=9)
        ax.set_ylabel(r"$X_T^*(\xi_T)$", fontsize=9)
        ax.set_xlim(xi[0], xi[-1])
        ax.set_ylim(bottom=0)

    fig.suptitle(
        "Figures 2–3 Reconstruction: RVaR Optimal Terminal-Wealth Profiles",
        fontsize=12, fontweight="bold",
    )
    plt.savefig(os.path.join(output_dir, "exp2_terminal_wealth.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\n  Saved: exp2_terminal_wealth.png")


def save_summary_table(results: list[dict], output_dir: str) -> pd.DataFrame:
    """Save a summary CSV of budget errors and continuity."""
    rows = []
    for res in results:
        row = {
            "case": res["name"],
            "alpha": res["alpha"],
            "beta": res["beta"],
            "lambda": res["lam"],
            "scenario": res["sol"].scen.scenario,
            "budget_error": f"{res['budget_error']:.4e}",
        }
        for k, v in res["continuity"].items():
            row[f"continuity_{k}"] = f"{v:.2e}"
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "exp2_summary.csv"), index=False)
    print("  Saved: exp2_summary.csv")
    return df


def main() -> None:
    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "results")
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "="*70)
    print("  EXP 2: RVaR Optimal Terminal-Wealth Profiles")
    print("="*70)

    results = []
    for name, cfg in CASES.items():
        res = run_case(name, cfg["alpha"], cfg["beta"], cfg["lam"])
        results.append(res)

    plot_all_cases(results, output_dir)
    df = save_summary_table(results, output_dir)

    print("\n  Summary table:")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
