"""
Experiment 1: Structural replication of the RVaR convex-envelope solution.

Produces four convex-envelope plots corresponding to the four qualitative cases:
  1. lambda = 0, Scenario 1
  2. 0 < lambda < 1, Scenario 1
  3. lambda = 0, Scenario 2
  4. 0 < lambda < 1, Scenario 2

Also records scenario labels, d_alpha, d_beta, k_alpha, contact points, and
diagnostics showing convexity and envelope dominance.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd

from src.model import BSParams
from src.transforms import varphi_lambda, dvarphi_ds
from src.scenarios import classify_scenario, solve_contact_points
from src.convex_envelope import (
    analytical_convex_envelope,
    numerical_convex_envelope,
    envelope_diagnostics,
)
from src.terminal_wealth import solve_rvar


# ── Default model parameters ──────────────────────────────────────────────────
PARAMS = BSParams(x=1.0, T=1.0, r=0.05, sigma=0.15, theta=0.4)

# ── Parameter tuples for the four cases ──────────────────────────────────────
# Chosen to satisfy the intended scenario × lambda regime.
# These are illustrative reconstructions; exact paper Figure 1 parameters
# are not disclosed.

CASES = {
    "Sc1_lam0":    dict(alpha=0.20, beta=0.60, lam=0.0,  label="Scen 1, λ=0"),
    "Sc1_lam_int": dict(alpha=0.20, beta=0.60, lam=0.5,  label="Scen 1, 0<λ<1"),
    "Sc2_lam0":    dict(alpha=0.01, beta=0.50, lam=0.0,  label="Scen 2, λ=0"),
    "Sc2_lam_int": dict(alpha=0.01, beta=0.50, lam=0.5,  label="Scen 2, 0<λ<1"),
}

# Dense grid on s in (eps, 1-eps)
EPS_GRID = 1e-4
S_GRID = np.linspace(EPS_GRID, 1 - EPS_GRID, 3000)


def run_case(name: str, alpha: float, beta: float, lam: float) -> dict:
    """
    Run one case: classify scenario, solve contact points, build envelope.

    Returns a dict with all relevant outputs and diagnostics.
    """
    sol = solve_rvar(alpha, beta, lam, PARAMS)
    scen = sol.scen
    cp = sol.cp

    phi_vals = varphi_lambda(S_GRID, alpha, beta, lam, PARAMS)
    delta_analytical = analytical_convex_envelope(S_GRID, alpha, beta, lam, scen, cp, PARAMS)
    hull_s, hull_phi, delta_numerical = numerical_convex_envelope(S_GRID, alpha, beta, lam, PARAMS)

    diag = envelope_diagnostics(S_GRID, delta_analytical, phi_vals)

    print(f"\n{'='*60}")
    print(f"  Case: {name}  (alpha={alpha}, beta={beta}, lambda={lam})")
    print(f"{'='*60}")
    print(f"  Scenario   : {scen.scenario}")
    print(f"  d_alpha    : {scen.d_alpha:.6f}")
    print(f"  d_beta     : {scen.d_beta:.6f}")
    print(f"  k_alpha    : {scen.k_alpha:.6f}")
    print(f"  w(alpha)   : {scen.wa:.6f}")
    print(f"  w(beta)    : {scen.wb:.6f}")

    if cp.t0_lam is not None:
        print(f"  t0(lambda) : {cp.t0_lam:.8f}  (residual: {cp.residual_t0_lam:.2e})")
    if cp.t0 is not None:
        print(f"  t0         : {cp.t0:.8f}  (residual: {cp.residual_t0:.2e})")
    if cp.t1_lam is not None:
        print(f"  t1(lambda) : {cp.t1_lam:.8f}  (residual: {cp.residual_t1_lam:.2e})")
    if cp.t2_lam is not None:
        print(f"  t2(lambda) : {cp.t2_lam:.8f}")

    print(f"\n  Diagnostics:")
    print(f"    Convex envelope convex?     : {diag['is_convex']}")
    print(f"    Max violation phi-dominance : {diag['max_violation_of_phi']:.2e}")
    print(f"    Min margin phi - delta      : {diag['min_margin_phi_minus_delta']:.2e}")

    return {
        "name": name,
        "alpha": alpha, "beta": beta, "lam": lam,
        "scen": scen, "cp": cp,
        "phi_vals": phi_vals,
        "delta_analytical": delta_analytical,
        "delta_numerical": delta_numerical,
        "hull_s": hull_s, "hull_phi": hull_phi,
        "diagnostics": diag,
    }


def plot_all_cases(results: list[dict], output_dir: str) -> None:
    """
    Produce a 2x2 subplot of convex envelopes for all four cases.
    """
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    case_keys = list(CASES.keys())
    for idx, key in enumerate(case_keys):
        res = next(r for r in results if r["name"] == key)
        ax = fig.add_subplot(gs[idx // 2, idx % 2])

        s = S_GRID
        phi = res["phi_vals"]
        delta_a = res["delta_analytical"]
        delta_n = res["delta_numerical"]
        scen = res["scen"]
        cp = res["cp"]
        lam = res["lam"]
        alpha = res["alpha"]
        beta = res["beta"]

        ax.plot(s, phi, color="steelblue", lw=1.8, label=r"$\varphi_\lambda(s)$", zorder=3)
        ax.plot(s, delta_a, color="firebrick", lw=2.2, ls="--",
                label=r"$\delta_\lambda(s)$ analytical", zorder=4)
        ax.plot(s, delta_n, color="darkorange", lw=1.0, ls=":",
                label=r"$\delta_\lambda(s)$ numerical", zorder=2, alpha=0.8)

        # Mark boundary w(alpha), w(beta)
        ax.axvline(scen.wa, color="gray", ls=":", lw=0.8, alpha=0.6)
        ax.axvline(scen.wb, color="gray", ls=":", lw=0.8, alpha=0.6)
        ax.text(scen.wa, ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else 0.02,
                r"$w(\alpha)$", fontsize=8, color="gray", ha="center")
        ax.text(scen.wb, ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else 0.02,
                r"$w(\beta)$", fontsize=8, color="gray", ha="center")

        # Mark contact points
        for attr, marker_sym in [
            ("t0_lam", "^"), ("t0", "s"), ("t1_lam", "D"), ("t2_lam", "o")
        ]:
            t_val = getattr(cp, attr, None)
            if t_val is not None:
                phi_t = float(varphi_lambda(t_val, alpha, beta, lam, PARAMS))
                ax.plot(t_val, phi_t, marker=marker_sym, color="black",
                        markersize=7, zorder=5, label=f"Contact {attr}")

        ax.set_title(CASES[key]["label"] +
                     f"\nScenario {scen.scenario}", fontsize=10)
        ax.set_xlabel(r"$s$", fontsize=9)
        ax.set_ylabel(r"$\varphi_\lambda(s)$, $\delta_\lambda(s)$", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
        ax.set_xlim(0, 1)

    fig.suptitle(
        "Figure 1 Reconstruction: RVaR Convex Envelopes — Four Qualitative Cases",
        fontsize=12, fontweight="bold"
    )
    plt.savefig(os.path.join(output_dir, "exp1_convex_envelopes.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Saved: exp1_convex_envelopes.png")


def save_diagnostics_table(results: list[dict], output_dir: str) -> pd.DataFrame:
    """
    Save a diagnostics table (CSV + return DataFrame).
    """
    rows = []
    for res in results:
        scen = res["scen"]
        cp = res["cp"]
        diag = res["diagnostics"]
        rows.append({
            "case": res["name"],
            "alpha": res["alpha"],
            "beta": res["beta"],
            "lambda": res["lam"],
            "scenario": scen.scenario,
            "d_alpha": f"{scen.d_alpha:.6f}",
            "d_beta": f"{scen.d_beta:.6f}",
            "k_alpha": f"{scen.k_alpha:.6f}",
            "w_alpha": f"{scen.wa:.6f}",
            "w_beta": f"{scen.wb:.6f}",
            "t0_lam": f"{cp.t0_lam:.8f}" if cp.t0_lam else "—",
            "t0": f"{cp.t0:.8f}" if cp.t0 else "—",
            "t1_lam": f"{cp.t1_lam:.8f}" if cp.t1_lam else "—",
            "t2_lam": f"{cp.t2_lam:.8f}" if cp.t2_lam else "—",
            "residual_t0_lam": f"{cp.residual_t0_lam:.2e}" if not np.isnan(cp.residual_t0_lam) else "—",
            "residual_t0": f"{cp.residual_t0:.2e}" if not np.isnan(cp.residual_t0) else "—",
            "residual_t1_lam": f"{cp.residual_t1_lam:.2e}" if not np.isnan(cp.residual_t1_lam) else "—",
            "envelope_convex": diag["is_convex"],
            "max_violation": f"{diag['max_violation_of_phi']:.2e}",
        })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "exp1_diagnostics.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved: exp1_diagnostics.csv")
    return df


def main() -> None:
    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "results")
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "="*70)
    print("  EXP 1: RVaR Convex-Envelope Structural Replication")
    print("="*70)

    results = []
    for name, cfg in CASES.items():
        res = run_case(name, cfg["alpha"], cfg["beta"], cfg["lam"])
        results.append(res)

    # Verify scenario assignments match intended qualitative cases
    expected_scenarios = {
        "Sc1_lam0": 1, "Sc1_lam_int": 1,
        "Sc2_lam0": 2, "Sc2_lam_int": 2,
    }
    print("\n  Scenario verification:")
    for res in results:
        got = res["scen"].scenario
        expected = expected_scenarios[res["name"]]
        status = "✓" if got == expected else "✗ MISMATCH"
        print(f"    {res['name']}: expected Scenario {expected}, got {got}  {status}")

    plot_all_cases(results, output_dir)
    df = save_diagnostics_table(results, output_dir)
    print("\n  Diagnostics table:")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
