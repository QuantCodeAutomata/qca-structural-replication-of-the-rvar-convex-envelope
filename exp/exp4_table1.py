"""
Experiment 4: Exact reproduction of Table 1 — initial risky-asset positions pi_0.

Parameter grid:
  lambda in {0, 0.2, 0.4, 0.6, 0.8, 1.0}
  (alpha, beta) pairs: (0,0.01), (0,0.5), (0.01,0.02), (0.01,0.51),
                       (0.05,0.06), (0.05,0.55), (0.1,0.11), (0.1,0.6),
                       (0.2,0.21), (0.2,0.7)

GOP benchmark: lambda=1  =>  pi_0 = theta/sigma = 0.4/0.15 = 2.6667

The table is computed using the analytical f(0, xi) formulas from
src/initial_risky.py and central finite differences with eps=1e-6.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from src.model import BSParams
from src.terminal_wealth import solve_rvar, budget_error
from src.initial_risky import compute_pi0, _pi0_closed_form
from src.diagnostics import contact_point_residuals


PARAMS = BSParams(x=1.0, T=1.0, r=0.05, sigma=0.15, theta=0.4)

GOP_BENCHMARK = PARAMS.theta / PARAMS.sigma  # = 0.4 / 0.15 = 2.6667

LAMBDA_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

AB_PAIRS = [
    (0.00, 0.01),
    (0.00, 0.50),
    (0.01, 0.02),
    (0.01, 0.51),
    (0.05, 0.06),
    (0.05, 0.55),
    (0.10, 0.11),
    (0.10, 0.60),
    (0.20, 0.21),
    (0.20, 0.70),
]


def compute_row(alpha: float, beta: float) -> dict:
    """
    Compute pi_0 for one (alpha, beta) row across all lambda values.

    Returns dict with lambda -> pi_0, plus scenario info and diagnostics.
    """
    row = {"alpha": alpha, "beta": beta}
    diagnostics = {}

    for lam in LAMBDA_GRID:
        try:
            sol = solve_rvar(alpha, beta, lam, PARAMS)
            pi_dict = compute_pi0(sol, eps=1e-6)
            pi0_val = pi_dict["pi0"]
            be = budget_error(alpha, beta, lam, sol.scen, sol.thr, PARAMS, n_quad=10_000)
            cp_res = contact_point_residuals(sol)

            row[f"lambda={lam:.1f}"] = round(pi0_val, 4)
            diagnostics[lam] = {
                "scenario": sol.scen.scenario,
                "pi0_raw": pi0_val,
                "pi0_cf": pi_dict.get("pi0_closed_form"),
                "budget_error": be,
                "contact_residuals": cp_res,
            }
        except Exception as e:
            row[f"lambda={lam:.1f}"] = np.nan
            diagnostics[lam] = {"error": str(e)}
            print(f"    Error at (α={alpha}, β={beta}, λ={lam}): {e}")

    row["_diagnostics"] = diagnostics
    return row


def build_table1() -> tuple[pd.DataFrame, list[dict]]:
    """
    Build the full Table 1 and collect diagnostic data.

    Returns
    -------
    df_table    : pi_0 table (rows = alpha/beta pairs, columns = lambda values)
    all_diag    : list of per-row diagnostic dicts
    """
    rows = []
    all_diag = []

    for alpha, beta in AB_PAIRS:
        print(f"  Computing (α={alpha:.2f}, β={beta:.2f}) ...")
        row = compute_row(alpha, beta)
        diag = row.pop("_diagnostics")
        rows.append(row)
        all_diag.append({"alpha": alpha, "beta": beta, "diagnostics": diag})

    df = pd.DataFrame(rows)
    # Reorder columns
    lambda_cols = [f"lambda={l:.1f}" for l in LAMBDA_GRID]
    df = df[["alpha", "beta"] + lambda_cols]
    return df, all_diag


def print_table(df: pd.DataFrame) -> None:
    """Pretty-print Table 1."""
    print("\n" + "="*80)
    print("  TABLE 1: Initial Risky-Asset Amount pi_0")
    print("  (x=1, T=1, r=0.05, sigma=0.15, theta=0.4;  pi_0^GOP = 2.6667)")
    print("="*80)
    header = f"{'alpha':>6} {'beta':>6} " + " ".join(f"  λ={l:.1f}" for l in LAMBDA_GRID)
    print(header)
    print("-"*80)
    for _, r in df.iterrows():
        vals = " ".join(f"{r[f'lambda={l:.1f}']:>7.4f}" for l in LAMBDA_GRID)
        print(f"  {r['alpha']:5.2f}  {r['beta']:5.2f} {vals}")
    print("="*80)

    # Verify GOP column
    gop_vals = df["lambda=1.0"].values
    gop_ok = all(abs(v - GOP_BENCHMARK) < 1e-3 for v in gop_vals)
    print(f"\n  GOP column check (should be {GOP_BENCHMARK:.4f}): {'✓ PASS' if gop_ok else '✗ FAIL'}")
    print(f"  GOP values: {[f'{v:.4f}' for v in gop_vals]}")


def plot_table1(df: pd.DataFrame, output_dir: str) -> None:
    """Heat-map visualization of Table 1."""
    lambda_cols = [f"lambda={l:.1f}" for l in LAMBDA_GRID]
    mat = df[lambda_cols].values.astype(float)

    row_labels = [f"α={r['alpha']:.2f}, β={r['beta']:.2f}" for _, r in df.iterrows()]

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=GOP_BENCHMARK * 1.1)
    plt.colorbar(im, ax=ax, label=r"$\pi_0$")

    ax.set_xticks(range(len(LAMBDA_GRID)))
    ax.set_xticklabels([f"λ={l:.1f}" for l in LAMBDA_GRID], fontsize=10)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=8,
                    color="black" if v < GOP_BENCHMARK * 0.6 else "white")

    ax.set_title(
        r"Table 1 Replication: Initial Risky-Asset Amount $\pi_0$" + "\n"
        r"($x=1,\ T=1,\ r=0.05,\ \sigma=0.15,\ \theta=0.4$)",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "exp4_table1_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: exp4_table1_heatmap.png")


def plot_pi0_vs_lambda(df: pd.DataFrame, output_dir: str) -> None:
    """Line plot of pi_0 vs lambda for each (alpha, beta) pair."""
    lambda_cols = [f"lambda={l:.1f}" for l in LAMBDA_GRID]
    fig, ax = plt.subplots(figsize=(9, 5))
    cmap = plt.colormaps.get_cmap("tab10").resampled(len(AB_PAIRS))

    for i, (alpha, beta) in enumerate(AB_PAIRS):
        row = df[(df["alpha"] == alpha) & (df["beta"] == beta)].iloc[0]
        vals = [row[col] for col in lambda_cols]
        ax.plot(LAMBDA_GRID, vals, "o-", color=cmap(i), lw=1.5,
                label=f"α={alpha:.2f}, β={beta:.2f}")

    ax.axhline(GOP_BENCHMARK, color="black", ls="--", lw=1.0, label=f"GOP={GOP_BENCHMARK:.4f}")
    ax.set_xlabel(r"$\lambda$", fontsize=10)
    ax.set_ylabel(r"$\pi_0$", fontsize=10)
    ax.set_title(r"$\pi_0$ vs $\lambda$ for All (α, β) Pairs", fontsize=11)
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    ax.grid(True, ls=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "exp4_pi0_vs_lambda.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: exp4_pi0_vs_lambda.png")


def save_diagnostic_table(all_diag: list[dict], output_dir: str) -> pd.DataFrame:
    """Expand diagnostic data into a flat DataFrame and save as CSV."""
    rows = []
    for entry in all_diag:
        alpha = entry["alpha"]
        beta = entry["beta"]
        for lam, d in entry["diagnostics"].items():
            if "error" in d:
                continue
            cp = d.get("contact_residuals", {})
            rows.append({
                "alpha": alpha,
                "beta": beta,
                "lambda": lam,
                "scenario": d.get("scenario"),
                "pi0": f"{d['pi0_raw']:.6f}",
                "pi0_cf": f"{d['pi0_cf']:.6f}" if d.get("pi0_cf") is not None else "—",
                "budget_error": f"{d['budget_error']:.2e}",
                "res_t0_lam": f"{cp.get('residual_t0_lam', np.nan):.2e}" if not np.isnan(cp.get("residual_t0_lam", np.nan)) else "—",
                "res_t0": f"{cp.get('residual_t0', np.nan):.2e}" if not np.isnan(cp.get("residual_t0", np.nan)) else "—",
                "res_t1_lam": f"{cp.get('residual_t1_lam', np.nan):.2e}" if not np.isnan(cp.get("residual_t1_lam", np.nan)) else "—",
            })
    df_diag = pd.DataFrame(rows)
    df_diag.to_csv(os.path.join(output_dir, "exp4_diagnostics.csv"), index=False)
    print("  Saved: exp4_diagnostics.csv")
    return df_diag


def main() -> None:
    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "results")
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "="*70)
    print("  EXP 4: Table 1 Replication — Initial Risky-Asset Amounts")
    print("="*70)
    print(f"  GOP benchmark: theta/sigma = {PARAMS.theta}/{PARAMS.sigma} = {GOP_BENCHMARK:.4f}")

    df_table, all_diag = build_table1()

    print_table(df_table)

    # Save main table
    df_table.to_csv(os.path.join(output_dir, "exp4_table1.csv"), index=False)
    print("\n  Saved: exp4_table1.csv")

    # Plots
    plot_table1(df_table, output_dir)
    plot_pi0_vs_lambda(df_table, output_dir)

    # Diagnostic table
    df_diag = save_diagnostic_table(all_diag, output_dir)
    print("\n  Diagnostic table (first 10 rows):")
    print(df_diag.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
