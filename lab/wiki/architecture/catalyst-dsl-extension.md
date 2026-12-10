---
type: design
title: Catalyst DSL Extension (@sellke_network)
description: Frozen specification of the @sellke_network macro and [misc] dwell-time convention extending Catalyst.jl (v17.1+ spike-pinned) while outputting a ModelingToolkitBase-backed Markovian-surrogate ReactionSystem.
tags:
  - architecture
  - dsl
  - catalyst
  - modelingtoolkit
  - macros
status: frozen
updated: 2026-12-09
---

# Catalyst DSL Extension (`@sellke_network`)

## 1. Design Goals

1. **Strict superset of Catalyst `@reaction_network` (resolved package tuple pinned in Milestone 0):** Every valid `@reaction_network` block works verbatim inside `@sellke_network`.
2. **Returns a genuine `Catalyst.ReactionSystem` with a moment-and-routing-matched Markovian surrogate:** Lowered output is a standard `Catalyst.ReactionSystem` backed by `ModelingToolkitBase.jl`, carrying Sellke extensions in typed system metadata (`SellkeMetadata`, with M0 survival spike + committed out-of-band fallback). Rather than naive reciprocal means (`1/E[τ_k]`), surrogate rates match both mean sojourn and embedded routing:
   - Single exit: $q = 1/\mathbb{E}[D]$
   - `BranchingSojourn`: $q_k = p_k / \sum_j p_j \mathbb{E}[D_j]$
   - `CompetingRisks`: $q_k = \pi_k / \mathbb{E}[\min \tau]$ where $\pi_k = \int_0^\infty f_k(t)\prod_{j\ne k}\bar{F}_j(t)\,dt$
   This reproduces NGM **$R_0$ and deterministic final size exactly** (including competing mortality) whenever infectivity is constant within compartments; only transient growth rate $r$ and age-dependent infectivity models differ. Never silently execute Sellke dwell metadata on a CTMC surrogate.
3. **Isolated adapter (`src/adapter.jl`):** All upstream Catalyst/MTK accessors are isolated in a versioned adapter validated by M0 parity tests.
4. **Authoring tiers & strict conflict errors (no silent precedence):** Specifying exits for the *same* compartment across multiple tiers with differing semantics (`CompetingRisks` vs. `BranchingSojourn` or conflicting distributions) raises a hard error.
   - **v0.1 core:** `@sellke_network` macro + programmatic `with_sellke(rs; ...)` / `SellkeProblem(rs, u0, tspan, p; ...)`.
   - **Post-v0.1 optional tier:** Zero-macro Catalyst `[misc = (dwell = ...)]` (literal shape/CV only; cannot sweep dwell parameters via `remake`; multi-exit requires identical specs across exits, routing from Catalyst rates, shared mean $1/\sum k_j$, and errors on disagreement).

## 2. Extended DSL Syntax (`@sellke_network`)

### 2.1 Non-Exponential Passage Times (`~` Distribution Syntax)

Prefixing an autonomous transition with `~` declares an arbitrary `Distributions.jl` passage time (supporting symbolic parameters):

```julia
using Catalyst, Sellke, Distributions

seir = @sellke_network begin
    @parameters β σ k_E α_I λ_I N
    β / N, S + I --> E + I
    ~ Gamma(k_E, 1 / (k_E * σ)), E --> I
    ~ Weibull(α_I, λ_I), I --> R
end
```

Optional explicit mean rate for custom/empirical distributions:
```julia
(~ my_empirical_dist(θ), mean_rate = γ), I --> R
```

### 2.2 Competing Risks vs. Branching-Then-Sojourn (`@branch`)

See [ADR-003](../decisions/adr-003-competing-vs-branching.md).

- **Default (Competing Risks):** Multiple bare `~ Dist` exits from compartment `I` draw independent latent failure times $\min_k \tau_k$.
- **Explicit Branching-Then-Sojourn (`@branch`):** Draw destination according to probability weights, then draw the conditional passage time:
  ```julia
  @branch I begin
      p_H,     ~ LogNormal(μ_H, σ_H), I --> H
      1 - p_H, ~ Weibull(α_R, λ_R),   I --> R
  end
  ```
- **Restriction:** Non-exponential dwell specs are valid only on **autonomous** compartments (state-independent per-capita exits). Placing `~ Dist` on a driven compartment raises an explicit compile-time error unless an explicit age-dependent hazard is declared.

### 2.3 Species Heterogeneity & Age-of-Infection Profiles

```julia
het_sir = @sellke_network begin
    @parameters β γ k_s k_i N
    @species S(t) [susceptibility = Gamma(k_s, 1 / k_s)]
    @species I(t) [infectivity = Gamma(k_i, 1 / k_i)]
    @species R(t)
    β / N, S + I --> 2I
    ~ Gamma(3.0, 1 / (3.0 * γ)), I --> R
end
```

For Kermack–McKendrick / Ball (2026) varying infectivity profiles:
```julia
km_sir = @sellke_network begin
    @parameters β k θ N
    @infectivity I(τ) = β * pdf(Gamma(k, θ), τ)   # cumulative kernel auto-inferred via cdf
    1 / N, S + I --> 2I
    ~ Gamma(k, θ), I --> R
end
```

### 2.4 Zero-Macro Catalyst `[misc]` Dwell Convention

For users preferring unmodified `@reaction_network` syntax:

```julia
rn = @reaction_network begin
    β / N, S + I --> E + I
    σ, E --> I, [misc = (dwell = :gamma, shape = 3.0)]   # Gamma(shape=3, scale=1/(3σ))
    γ, I --> R, [misc = (dwell = :fixed,)]               # Dirac(1/γ)
end
```

Supported `:dwell` tags: `:exponential` (default), `:gamma` (`shape`), `:weibull` (`shape`), `:lognormal` (`cv`), `:fixed` (deterministic `1/rate`). Multi-exit compartments using `[misc]` must share one identical spec across exits (semi-Markov routing with probabilities proportional to rates).

### 2.5 Explicit Metadata Tags & Auxiliary Counters

Users may tag species roles (`[sellke_species = :counter]` for incidence counters like `S + I --> 2I + C`) or reaction annotations (`[sellke_role = :import]`, `[sellke_role = :transmission]`) to opt into unambiguous individual lifts without heuristics.

## 3. AST Lowering & Symbolic Mean-Rate Synthesis

```mermaid
flowchart TD
    SRC["@sellke_network begin ... end"] --> PARSE["AST Pre-Pass"]
    PARSE --> EXTRACT["Extract Sellke Directives:\n• ~ Dist transitions & @branch\n• @infectivity profiles\n• species [susceptibility / infectivity / counter]\n• reaction [sellke_role]"]
    PARSE --> REWRITE["Rewrite to Pure Catalyst AST:\n• Replace ~ Dist with symbolic_mean_rate(Dist)\n• Expand @branch to p_k * mean_rate_k\n• Register any extra symbolic params in @parameters\n• Strip Sellke-only bracket keys"]
    REWRITE --> CAT["Delegate to Catalyst.@reaction_network"]
    EXTRACT --> META["Build typed SellkeMetadata"]
    CAT --> ATTACH["ModelingToolkitBase.setmetadata(rs, SellkeMetadataKey, meta)"]
    META --> ATTACH
    ATTACH --> OUT["Standard Catalyst ReactionSystem\n(Markovian surrogate when dwell specs present)"]
```

| Distribution Expression | Synthesized Catalyst Fallback Rate |
|---|---|
| `Exponential(θ)` | `1 / θ` |
| `Gamma(k, θ)` / `Erlang(k, θ)` | `1 / (k * θ)` |
| `Dirac(τ)` | `1 / τ` |
| `Uniform(a, b)` | `2 / (a + b)` |
| `LogNormal(μ, σ)` | `exp(-μ - σ^2 / 2)` |
| `Weibull(α, θ)` | `1 / (θ * SpecialFunctions.gamma(1 + 1 / α))` |
| Custom / unknown | User-provided `mean_rate`, else `1.0` (emits diagnostic note) |

**Important:** Because Catalyst's `[misc]` does not track symbolic parameters, `@sellke_network` explicitly harvests all parameter symbols referenced inside `~ Dist`, `@branch`, `@infectivity`, and species heterogeneity expressions and injects them into Catalyst's `@parameters` block so they are first-class parameters of the resulting `ReactionSystem`!

## Related Notes

- [ADR-001: Extending Catalyst DSL](../decisions/adr-001-catalyst-dsl-and-adapter.md)
- [ADR-003: Competing Risks vs. Branching Sojourns](../decisions/adr-003-competing-vs-branching.md)
- [Model IR, Structural Classifier & Compilation](model-ir-and-compilation.md)
