# Experimental Results

**Project:** Structural Replication of the RVaR Convex-Envelope Solution  
**Model:** One-risky-asset Black-Scholes complete market  
**Parameters:** x=1, T=1, r=0.05, σ=0.15, θ=0.4  
**GOP benchmark:** π₀^GOP = θ/σ = 0.4/0.15 = **2.6667**

---

## Exp 1 — RVaR Convex-Envelope Geometry & Scenario Classification

**Objective:** Verify the two distinct convex-envelope regimes (Scenario 1 / Scenario 2)  
and confirm that contact-point root equations have near-zero residuals.

### Scenario classification and key scalars

| Case | α | β | λ | Scenario | d_α | d_β | k_α | w(α) | w(β) |
|------|---|---|---|----------|-----|-----|-----|------|------|
| Sc1_lam0   | 0.20 | 0.60 | 0.0 | **1** | 1.9341 | 0.0000 | 1.4912 | 0.3294 | 0.7432 |
| Sc1_lam_int| 0.20 | 0.60 | 0.5 | **1** | 1.3539 | 0.5994 | 1.3410 | 0.3294 | 0.7432 |
| Sc2_lam0   | 0.01 | 0.50 | 0.0 | **2** | 0.8718 | 0.0000 | 1.0278 | 0.0270 | 0.6554 |
| Sc2_lam_int| 0.01 | 0.50 | 0.5 | **2** | 0.6495 | 0.5416 | 1.0723 | 0.0270 | 0.6554 |

### Contact points and residuals

| Case | Contact pts | Value(s) | Residual |
|------|-------------|----------|----------|
| Sc1_lam0   | (none required) | — | — |
| Sc1_lam_int| t₀(λ) | 0.9962 | −8.88e-16 |
| Sc2_lam0   | t₀    | 0.0658 | −3.33e-16 |
| Sc2_lam_int| t₁(λ)=0.2385, t₂(λ)=0.9807 | | 0.00e+00 |

### Diagnostics

- **Convex envelope convex:** True (all 4 cases)  
- **Max φ-dominance violation:** 0.00e+00 (δ_λ ≤ φ_λ everywhere)  
- **Scenario verification:** all 4 cases match expected scenario labels ✓

**Output:** `results/exp1_convex_envelopes.png`, `results/exp1_diagnostics.csv`

---

## Exp 2 — RVaR Optimal Terminal-Wealth Structures

**Objective:** Reproduce piecewise X_T(ξ_T) profiles for all four qualitative cases  
and validate budget feasibility and boundary continuity.

### Summary

| Case | α | β | λ | Scenario | Budget Error | Interior continuity |
|------|---|---|---|----------|-------------|---------------------|
| Sc1_lam0    | 0.20 | 0.60 | 0.0 | 1 | 2.55e-05 | n/a (digital payoff) |
| Sc1_lam_int | 0.20 | 0.60 | 0.5 | 1 | 1.85e-05 | ξ̂: 1.41e-06 ✓ |
| Sc2_lam0    | 0.01 | 0.50 | 0.0 | 2 | 4.76e-05 | ξ̃: 1.08e-06 ✓ |
| Sc2_lam_int | 0.01 | 0.50 | 0.5 | 2 | 2.50e-05 | ξ̄: 1.11e-06, ξ̲: 1.11e-06 ✓ |

### Key payoff levels

| Case | Payoff level | Value |
|------|-------------|-------|
| Sc1_lam0    | X_RVaR^(0) = x/(E[ξ_T](1-w(α))) | ~1.572 |
| Sc1_lam_int | X̂_RVaR = λx/ξ̂ | 1.4097 |
| Sc2_lam0    | X̃_RVaR = x/((β-α)ξ̃) | 1.0835 |
| Sc2_lam_int | X̲_RVaR = A_λx/ξ̄ | 1.1102 |

### Observed payoff regions

- **Sc1_lam0 (λ=0):** Digital — zero wealth for ξ_T > ξ_{1-α}, constant otherwise ✓  
- **Sc1_lam_int (0<λ<1):** GOP / flat / GOP three-region profile ✓  
- **Sc2_lam0 (λ=0):** Zero / 1/ξ_T / constant three-region profile ✓  
- **Sc2_lam_int (0<λ<1):** λ/ξ_T / A_λ/ξ_T / constant / λ/ξ_T four-region profile ✓

Budget errors are O(10⁻⁵), attributable to quadrature truncation of the unbounded ξ_T support.  
Interior boundary continuity errors are O(10⁻⁶) (machine precision).

**Output:** `results/exp2_terminal_wealth.png`, `results/exp2_summary.csv`

---

## Exp 3 — RVaR vs ES Comparison and VaR-Limit Validation

**Parameters (Figure 4):** RVaR: λ=0.8, α=0.2, β=0.6; ES: λ=0.8, α=0, β=0.6

### RVaR vs ES structural comparison

| Model | α | β | λ | Scenario | ξ_{1-α} | Budget error |
|-------|---|---|---|----------|---------|-------------|
| RVaR  | 0.2 | 0.6 | 0.8 | 2 | 1.2296 | 7.50e-06 |
| ES    | 0.0 | 0.6 | 0.8 | 2 | ∞ | 8.33e-06 |

**Key difference:** RVaR excludes the α=20% worst states (ξ_T > ξ_{0.8} ≈ 1.23 admits
a finite zero-wealth region), while ES averages over all tail states so ξ_{1-α} = ∞.

### ES convergence (α → 0, β=0.6, λ=0.8)

| α | Scenario | sup‖X_T^RVaR − X_T^ES‖∞ | Budget error |
|---|---------|--------------------------|-------------|
| 0.1000 | 2 | 0.2273 | 8.00e-06 |
| 0.0500 | 2 | 0.1965 | 8.18e-06 |
| 0.0100 | 2 | 0.1497 | 8.31e-06 |
| 0.0010 | 2 | 0.1103 | 8.33e-06 |
| 0.0001 | 2 | 0.0001 | 8.33e-06 |

**Conclusion:** Monotone sup-norm convergence to zero as α → 0, confirming RVaR → ES ✓

### VaR-limit convergence (β → α=0.1, λ=0.8)

| ε = β−α | β | Scenario | sup‖ΔX_T‖∞ | Budget error |
|---------|---|----------|------------|-------------|
| 0.200 | 0.300 | 1 | — | 1.71e-05 |
| 0.100 | 0.200 | 1 | 0.0000 | 1.71e-05 |
| 0.010 | 0.110 | 1 | 0.0000 | 1.71e-05 |
| 0.001 | 0.101 | 1 | 0.0000 | 1.71e-05 |

**Conclusion:** Terminal-wealth profile stabilises immediately to the VaR-limit structure
once β is within 0.1 of α, confirming RVaR → VaR as β ↓ α ✓

**Output:** `results/exp3_rvar_vs_es.png`, `results/exp3_rvar_es_convergence.png`,  
`results/exp3_rvar_var_convergence.png`, `results/exp3_comparison_table.csv`,  
`results/exp3_es_convergence.csv`, `results/exp3_var_convergence.csv`

---

## Exp 4 — Table 1 Replication: Initial Risky-Asset Positions π₀

**Objective:** Reproduce the paper's Table 1 to 4 decimal places.  
π₀ computed via numerical differentiation of f(0,ξ) = E[h(ξ·Z_T)·Z_T].

### Replicated Table 1 (π₀)

| α | β | λ=0 | λ=0.2 | λ=0.4 | λ=0.6 | λ=0.8 | λ=1 |
|---|---|-----|-------|-------|-------|-------|-----|
| 0.00 | 0.01 | 0.0000 | 0.0000 | 0.0196 | 0.2396 | 0.9544 | 2.6667 |
| 0.00 | 0.50 | 0.0000 | 0.2508 | 0.4366 | 0.8647 | 1.6463 | 2.6667 |
| 0.01 | 0.02 | 0.4275 | 0.3965 | 0.3820 | 0.5472 | 1.1687 | 2.6667 |
| 0.01 | 0.51 | 0.3554 | 0.5158 | 0.6436 | 1.0064 | 1.7177 | 2.6667 |
| 0.05 | 0.06 | 1.3717 | 1.2472 | 1.1327 | 1.1512 | 1.5475 | 2.6667 |
| 0.05 | 0.55 | 1.3717 | 1.2697 | 1.2437 | 1.4236 | 1.9292 | 2.6667 |
| 0.10 | 0.11 | 2.2236 | 1.9984 | 1.7791 | 1.6551 | 1.8452 | 2.6667 |
| 0.10 | 0.60 | 2.2236 | 2.0024 | 1.8389 | 1.8464 | 2.1462 | 2.6667 |
| 0.20 | 0.21 | 3.5974 | 3.1869 | 2.7782 | 2.4182 | 2.2800 | 2.6667 |
| 0.20 | 0.70 | 3.5974 | 3.1902 | 2.8237 | 2.5658 | 2.5231 | 2.6667 |

### Validation checks

- **GOP column (λ=1):** All 10 rows = 2.6667 ✓  
- **Budget errors:** range [2e-10, 3.4e-04]; all ≤ 3.5e-04 ✓  
- **Root residuals:** all contact-point equations satisfied to ≤ 1e-12 ✓  
- **Scenario classification:** consistent across all 60 cells ✓

### Qualitative observations confirmed

1. **λ=0, narrow (β−α≈0.01):** Exposure rises sharply with α (0 → 3.60)  
2. **Non-monotone in λ:** Several rows (e.g., α=0.20, β=0.21) show a U-shape in λ  
3. **Non-monotone in β:** Wider β often raises π₀ but not uniformly  
4. **Large α, small β−α:** Highest exposures (e.g., 3.5974 at α=0.2, β=0.21, λ=0)  
5. **α=0 rows:** λ=0 always yields π₀=0 (pure bond; zero-risk limit)

**Output:** `results/exp4_table1.csv`, `results/exp4_table1_heatmap.png`,  
`results/exp4_pi0_vs_lambda.png`, `results/exp4_diagnostics.csv`

---

## Test Suite

**83 tests passing** across all source modules  
(`tests/test_black_scholes.py`, `test_phi_lambda.py`, `test_scenarios.py`,  
`test_terminal_wealth.py`, `test_initial_risky.py`)

Run with: `pytest tests/ -q`
