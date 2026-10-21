# RVaR Convex-Envelope Structural Replication

Numerical replication of the dynamic mean-Range Value-at-Risk (RVaR) portfolio
selection framework in a one-asset Black-Scholes complete market, following the
analytical structure of optimal terminal-wealth under RVaR.

## Model Setup

| Parameter | Value |
|-----------|-------|
| Initial wealth x | 1 |
| Horizon T | 1 |
| Risk-free rate r | 0.05 |
| Volatility σ | 0.15 |
| Market price of risk θ | 0.4 |
| GOP benchmark π₀^GOP = θ/σ | **2.6667** |

RVaR parameters: 0 ≤ α < β ≤ 1, λ ∈ [0, 1].

## Repository Structure

```
├── data/                     # (No empirical data required)
├── src/
│   ├── model.py              # Black-Scholes SPD: G_ξ, F_ξ, E[ξ_T]
│   ├── transforms.py         # w(s), w⁻¹(s), φ_λ(s) and derivatives
│   ├── scenarios.py          # Scenario 1/2 classification, contact-point roots
│   ├── terminal_wealth.py    # Piecewise X_T(ξ_T) for all four regimes
│   ├── convex_envelope.py    # Numerical lower-convex-envelope δ_λ
│   ├── initial_risky.py      # π₀ via f(0,ξ)=E[h(ξ·Z_T)·Z_T] differentiation
│   └── diagnostics.py        # Budget, continuity, and convexity checks
├── exp/
│   ├── exp1_convex_envelope.py   # Four-case φ_λ / δ_λ plots + diagnostics
│   ├── exp2_terminal_wealth.py   # X_T(ξ_T) profiles + budget/continuity validation
│   ├── exp3_rvar_vs_es.py        # RVaR vs ES comparison; α→0 and β→α limits
│   └── exp4_table1.py            # Full Table 1 replication (60-cell π₀ grid)
├── tests/                    # 83 pytest tests covering all src modules
└── results/
    ├── RESULTS.md            # Numerical findings and tables
    ├── exp1_convex_envelopes.png
    ├── exp2_terminal_wealth.png
    ├── exp3_rvar_vs_es.png
    ├── exp4_table1.csv
    └── ...
```

## Experiments

### Exp 1 — Convex-Envelope Geometry
Constructs φ_λ and its lower convex envelope δ_λ for four parameter tuples spanning
Scenario 1 (λ=0), Scenario 1 (0<λ<1), Scenario 2 (λ=0), and Scenario 2 (0<λ<1).
Verifies convexity of δ_λ, δ_λ ≤ φ_λ everywhere, and near-zero contact-point residuals.

### Exp 2 — Terminal-Wealth Structures
Plots X_T(ξ_T) for the same four cases. Validates budget feasibility (|E[ξ_T X_T]−x| ≈ 0)
and interior boundary continuity at all regime thresholds.

### Exp 3 — RVaR vs ES and Limit Validation
Compares RVaR (α=0.2, β=0.6, λ=0.8) with ES (α=0, same β, λ). Tracks sup-norm
convergence as α→0 (RVaR→ES) and as β↓α (RVaR→VaR).

### Exp 4 — Table 1 Replication
Reproduces the 10×6 grid of initial risky-asset amounts π₀ for the paper's exact
(α, β, λ) grid. GOP column = 2.6667 throughout; root residuals ≤ 1e-12.

## Usage

```bash
# Install dependencies
pip install numpy scipy pandas matplotlib

# Run all experiments
python exp/exp1_convex_envelope.py
python exp/exp2_terminal_wealth.py
python exp/exp3_rvar_vs_es.py
python exp/exp4_table1.py

# Run tests
pytest tests/ -q
```

## Dependencies

- numpy, scipy, pandas, matplotlib
- pytest (testing)

No empirical market data or external API access is required.
