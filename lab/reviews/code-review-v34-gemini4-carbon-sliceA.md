# Round 34 Adversarial Audit Report — Gemini 4 Carbon (Slice A)

**Target:** `/Users/sdwfrost/Projects/sellke` at `HEAD = 06afb9c`  
**Total Confirmed Bugs:** **8** (**7** in Shared Diff `06afb9c` [4 High, 3 Medium]; **1** in Slice A [1 Medium])  
**Slice A Clean Files:** **15 / 16**

---

## Part 1: Shared Diff Audit (`git show 06afb9c -- src ext`)

- **`A-H1` [High]** — `src/diagnostics.jl:687-689`: `_gamma_logq_ad` subtracts an extra `_safe_log_ad(zz)` from `_stirling_log_poisson_pdf_ad(aa, zz)` for `a > 100` in the large-`z` asymptotic branch.
- **`A-H2` [High]** — `src/diagnostics.jl:915-959`: `_combine_ratio_partials_2` silently zeroes active finite partials (1D & multi-slot) when `|lx - lθ| > 745` or one term overflows, and retains primals in `comb` (`Inf - Inf = NaN`). Fix via slot-by-slot log-space combination with primals stripped.
- **`A-H3` [High]** — `src/laplace.jl:2138-2146`: `remaining_susceptibility_var(MultiHitThreshold{LogNormal})` evaluates `(1 + Inf) - Inf = NaN` in pure `Float64` when `0 < z <= 1e9` and `σ` is subnormal (`LogNormal(-1e-320, 1e-320)` at `H = 1.0`). Fix via `1 + (z - m(z)) / σ`.
- **`A-H4` [High]** — `src/laplace.jl:885-890` (and `src/diagnostics.jl:1478-1481`): premature linear `zp_ln / σ_ln_p` overflow before log-space combination corrupts finite `∂/∂H`, `∂/∂μ`, `∂/∂σ`.
- **`A-M1` [Medium]** — `src/laplace.jl:568-571`: `survival_laplace(MultiHitThreshold{Gamma})` misses the `zp == 0.0` shape-derivative sibling of `src/diagnostics.jl:1691-1698`.
- **`A-M2` [Medium]** — `src/diagnostics.jl:1695`: `max(1e-300, 1.0 - p0)` suffers catastrophic cancellation when `p0 = exp(lp_p) == 1.0`; use `-expm1(lp_p)`.
- **`A-M3` [Medium]** — `src/laplace.jl:1977-2004`: `remaining_susceptibility_var(MultiHitThreshold{Gamma})` drops `e^{-z}` and `O(z)` `∂(fac0)/∂H` terms in the tiny-`z` branch, giving wrong `∂/∂H` at `α = 2`.

---

## Part 2: Disjoint Slice A Audit (16 Files)

- **`A-M4` [Medium]** — `src/convert.jl:2365-2367`: `_chain_binomial_step!` crashes with `InexactError` on large finite entry Poisson mean `lam >= 9e18` (missed sibling of `R33-M4`/`R33-M9`).

### Clean Slice A Files (15 / 16)
`src/Sellke.jl`, `src/metadata.jl`, `src/dsl.jl`, `src/adapter.jl`, `src/classify.jl`, `src/problem.jl`, `src/interventions.jl`, `src/stratify.jl`, `ext/SellkeGraphsExt.jl`, `ext/SellkeJumpProcessesExt.jl`, `ext/SellkeOrdinaryDiffEqExt.jl`, `ext/SellkePDMPExt.jl`, `ext/SellkePhylodynamicsExt.jl`, `ext/SellkeQuadGKExt.jl`, `ext/SellkeReproductiveNumbersExt.jl`.
