# Combined Triangulated Adversarial Code Audit — Round 26 (`HEAD = 4f65553`)

- **Commit audited:** `4f65553` (`Fix all 84 confirmed bugs from Round 25 triangulated audit`)
- **Reviewers & rotated disjoint 3-slice partition (42 `src/` + `ext/` files + shared `4f65553` diff):**
  - **Claude Opus 5.5 (`--effort max`)** (`lab/reviews/code-review-v26-claude-opus55.md`) — Slice A (16 files) + shared diff: 27 findings (12/16 Slice A files `CLEAN`, including all 7 `ext/` files).
  - **Codex GPT-6.3 Astra (`high`, live Julia 1.13.4 + ForwardDiff 1.5.0)** (`lab/reviews/code-review-v26-codex-gpt63astra.md`) — Slice B (15 files) + shared diff: 35 live-verified findings (3/15 Slice B files `CLEAN`).
  - **Gemini 4 Carbon** (`lab/reviews/code-review-v26-gemini4-carbon.md`) — Slice C (11 files) + shared diff: 16 findings (4/11 Slice C files `CLEAN`).
- **Deduplicated Confirmed Total:** **56 unique confirmed findings** (**1 Critical**, **12 High**, **29 Medium**, **13 Low**, **1 Doc**; down from 84 in Round 25; **0 false positives**; **19/42 source/extension files CLEAN**).

---

## Cross-Reviewer Triangulation Summary (Multi-Reviewer Overlaps)

| Combined ID | Overlapping Reviewer IDs | Summary |
|---|---|---|
| `R26-C1` | `C-C1`, `A-M3` | `_logsurv_at_inf_ad(::LogNormal(μ, 0))` paste error (`UndefVarError` on `xp`/`tol`, `Bool` return) |
| `R26-H1` | `C-H2`, `A-M2`, `B-H5` | `_is_memoryless_exit_dist` primal-only Weibull `shape == 1` drops Dual shape tangent for pre-aged founders |
| `R26-H2` | `C-H3`, `A-H1` | `surrogate_rates_competing` `narrow_cont` double-counts atoms and infinite tails |
| `R26-H9` | `C-H4`, `B-M20` | `ctmc_transient`/`ctmc_sensitivity` throw before BigFloat fallback; `_expm_row_bigfloat` narrows `norm1` to `Float64` |
| `R26-M1` | `C-M1`, `B-M15` | Competing Pareto fast path overflows `expm1` for `α_act < 1` and underflows `s_last` |
| `R26-M3` | `C-M2`, `B-L4` | Pareto `:equilibrium` age sampler overflows `θ_p * (α_p / (α_p - 1))` and `exp(...)` |
| `R26-M5` | `A-L7`, `B-M13` | `_safe_cdf(::Truncated)` cancels when `c_lo >= 0.5` |
| `R26-M10` | `C-M3` (pt 1), `B-M10` | `remaining_susceptibility_var(MultiHitThreshold(Gamma), H)` wrong shape Dual at `α = 1` and `_gamma_inc(::Dual, ...)` error |
| `R26-M11` | `C-M3` (pt 2), `A-M8`, `A-L11` | `MultiHitThreshold(Weibull)` variance raw power overflow/underflow + `H == 0` / `α == 1, H == Inf` `NaN` |
| `R26-M12` | `A-L4`, `B-M9` | `remaining_susceptibility_var(MultiHitThreshold(Gamma/Erlang), H)` `NaN` near zero `H` |
| `R26-M13` | `C-M4`, `A-L5`, `B-M8` | `dwell_laplace(Truncated(Exponential))` returns `0.0` or `NaN` on overflowing `Δ / θ` or `αΔ` |
| `R26-M14` | `C-M5`, `A-L6`, `B-M11` | `LogNormal(μ, 0)` misclassified as heavy-tailed in `_has_zero_mgf_radius` and `dwell_laplace` |
| `R26-M16` | `C-M6`, `A-M4` | `_loglik_from_base(::NegativeBinomialReporting)` missing subnormal-mean guard |
| `R26-M18` | `A-L8`, `B-M18`, `B-M19` | Reciprocal scaling `1 / max_val` overflows for subnormal maxima in `sensitivity.jl` and `inference_ncp.jl` |
| `R26-M19` | `C-M8`, `A-L15`, `B-L6`, `B-L7` | Unclamped `ceil(Int, ...)` `InexactError` and subnormal/overflowing RK4 weighting in `gradients.jl`, `laplace.jl`, `experimental.jl` |
| `R26-L1` | `C-L1`, Claude Note #1 | Unreachable copy-paste `LogNormal` branch returning `Bool` in `_logpdf_ad` |

---

## Implementation Plan (3 Batches)

### Batch 1 — Slice A & Shared Core (9 files)
- `src/discrete_methods.jl`: `R26-H10` (`A-H2`), `R26-L3` (`A-L1`)
- `src/tree.jl`: `R26-M21` (`A-M5` + `!isfinite` rebuild guard)
- `src/waning.jl`: `R26-M20` (`C-M9`/`A-M6`), `R26-L4` (`A-L2`)
- `src/volterra_limits.jl`: `R26-L4` (`A-L2`), `R26-L5` (`A-L3`)
- `src/classify.jl`: `R26-H4` (`B-H1`)
- `src/problem.jl`: `R26-M28` (`B-M6`)
- `src/interventions.jl`: `R26-M29` (`B-M7`)
- `src/adapter.jl`: `R26-L10` (`B-L1`)
- `src/dsl.jl`: `R26-L11` (`B-L2`)

### Batch 2 — Slice B Solvers (7 files)
- `src/solvers/discrete.jl`: `R26-H3` (`A-H3`), `R26-H7` (`B-H4`), `R26-M22` (`A-M9`), `R26-M23` (`B-M1`), `R26-M24` (`B-M2`), `R26-D1` (`B-D1`)
- `src/solvers/network.jl`: `R26-M24` (`B-M2`), `R26-D1` (`B-D1`)
- `src/solvers/final_size.jl`: `R26-H5` (`B-H2`), `R26-H6` (`B-H3`)
- `src/solvers/individual.jl`: `R26-H5` (`B-H2`), `R26-M25` (`B-M3`), `R26-M26` (`B-M4`)
- `src/solvers/order_stat.jl`: `R26-M26` (`B-M4`)
- `src/solvers/hybrid.jl`: `R26-M26` (`B-M4`), `R26-M27` (`B-M5`)
- `src/solvers/rtc.jl`: `R26-L12` (`B-L3`)

### Batch 3 — Slice C Modules (10 files)
- `src/diagnostics.jl`: `R26-C1` (`C-C1`/`A-M3`), `R26-H1` (`C-H2`/`A-M2`/`B-H5`), `R26-H8` (`C-H1`), `R26-M7` (`B-M17`), `R26-M9` (`A-M7`), `R26-L1` (`C-L1`)
- `src/distributions.jl`: `R26-H2` (`C-H3`/`A-H1`), `R26-M1` (`C-M1`/`B-M15`), `R26-M2` (`B-M14`), `R26-M3` (`C-M2`/`B-L4`), `R26-M4` (`A-M1`), `R26-M5` (`A-L7`/`B-M13`), `R26-M6` (`B-M16`), `R26-M7` (`B-M17`), `R26-M8` (`A-L10`)
- `src/laplace.jl`: `R26-H12` (`B-H7`), `R26-M10` (`C-M3`/`B-M10`), `R26-M11` (`C-M3`/`A-M8`/`A-L11`), `R26-M12` (`A-L4`/`B-M9`), `R26-M13` (`C-M4`/`A-L5`/`B-M8`), `R26-M14` (`C-M5`/`A-L6`/`B-M11`), `R26-M15` (`B-M12`), `R26-M19` (`C-M8`/`A-L15`)
- `src/observations.jl`: `R26-H11` (`B-H6`), `R26-M16` (`C-M6`/`A-M4`), `R26-L2` (`C-L2`)
- `src/oracles.jl`: `R26-H9` (`C-H4`/`B-M20`), `R26-L7` (`A-L12`), `R26-L8` (`A-L13`), `R26-L9` (`A-L14`)
- `src/sensitivity.jl`: `R26-M17` (`C-M7`), `R26-M18` (`A-L8`/`B-M19`)
- `src/inference_ncp.jl`: `R26-M18` (`A-L8`/`B-M18`)
- `src/gradients.jl`: `R26-M19` (`C-M8`/`A-L15`/`B-L6`), `R26-L3` (`A-L1`), `R26-L6` (`A-L9`)
- `src/experimental.jl`: `R26-M19` (`A-L15`/`B-L7`)
- `src/noise.jl`: `R26-L13` (`B-L5`)
