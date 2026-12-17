# ===========================================================================
# Generalized Discrete-Time Sellke Methods:
#   1. Exact Discrete Finite-State Transition-Matrix & Sensitivity Oracle (§9.2, §12.2)
#   2. Exact Discrete Stochastic Differentiation: Single-Episode Boundary,
#      Complete-Path Binomial Score, and Local Weak Derivative (Signed-Row Fork) (§9.1-9.3)
#   3. Exact Truncated-Exponential Sampler, Mutually Exclusive Competing Exits
#      & Native Discrete Episode Non-Centered MCMC (pCN / Block Refresh) (§4, §8)
#   4. Hazard-Indexed Empirical-Process Diagnostics: Massart (1990) DKW Band &
#      Exact Discrete Gaussian Fluctuation Covariance Recursion (§7, §7.2)
#   5. Discrete-Time Network SIR Cavity Marginalization (§10)
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. Exact Discrete Finite-State Transition-Matrix & Sensitivity Oracle
# ---------------------------------------------------------------------------

"""
    ExactDiscreteOracle

Independent finite-state discrete-time Markov chain (DTMC) oracle for synchronous
binomial SIR on `(S, I, R)` with `S + I + R = N`:
- `states::Vector{Tuple{Int, Int, Int}}`: all reachable `(S, I, R)` states
- `state_index::Dict{Tuple{Int, Int, Int}, Int}`: inverse lookup
- `P::Matrix{Float64}`: row-stochastic transition matrix (`P[i, j] >= 0`, row sums 1)
- `dP::Dict{Symbol, Matrix{Float64}}`: exact analytical transition-matrix derivatives
  `∂P / ∂β` and `∂P / ∂γ` (row sums identically 0)
- `initial_index::Int`: index of `(S0, I0, N - S0 - I0)`
- `dt::Float64`: discrete step size `Δ`
"""
struct ExactDiscreteOracle
    states::Vector{Tuple{Int, Int, Int}}
    state_index::Dict{Tuple{Int, Int, Int}, Int}
    P::Matrix{Float64}
    dP::Dict{Symbol, Matrix{Float64}}
    initial_index::Int
    dt::Float64
end

function Base.show(io::IO, o::ExactDiscreteOracle)
    print(io, "ExactDiscreteOracle(n_states=$(length(o.states)), dt=$(o.dt), derivs=$(sort(collect(keys(o.dP)))))")
end

@inline function _binom_pmf_and_dp(n::Int, k::Int, p::Float64)::Tuple{Float64, Float64}
    if n == 0
        return (k == 0 ? 1.0 : 0.0, 0.0)
    end
    if p <= 0.0
        pmf = k == 0 ? 1.0 : 0.0
        dp = k == 0 ? -Float64(n) : (k == 1 ? Float64(n) : 0.0)
        return (pmf, dp)
    elseif p >= 1.0
        pmf = k == n ? 1.0 : 0.0
        dp = k == n ? Float64(n) : (k == n - 1 ? -Float64(n) : 0.0)
        return (pmf, dp)
    end
    pmf = Distributions.pdf(Distributions.Binomial(n, p), k)
    # Overflow-free exact binomial derivative: ∂_p B(n, k; p) = n * (B(n-1, k-1; p) - B(n-1, k; p))
    if n == 1
        dp = k == 1 ? 1.0 : -1.0
    else
        b_m1 = k > 0 ? Distributions.pdf(Distributions.Binomial(n - 1, p), k - 1) : 0.0
        b_0  = k < n ? Distributions.pdf(Distributions.Binomial(n - 1, p), k) : 0.0
        dp = Float64(n) * (b_m1 - b_0)
    end
    return (pmf, dp)
end

@inline function _dm_safe_prod3(a::Float64, b::Float64, c::Float64)::Float64
    (a == 0.0 || b == 0.0 || c == 0.0) && return 0.0
    ab = a * b
    if isfinite(ab) && abs(ab) >= floatmin(Float64)
        abc = ab * c
        if isfinite(abc) && abs(abc) >= floatmin(Float64)
            return abc
        end
    end
    ma, ea = frexp(a)
    mb, eb = frexp(b)
    mc, ec = frexp(c)
    return ldexp((ma * mb) * mc, ea + eb + ec)
end

@inline function _dm_safe_exp_prod(a::Float64, b::Float64, h::Float64)::Float64
    (a == 0.0 || b == 0.0) && return 0.0
    eh = exp(-h)
    if eh >= floatmin(Float64)
        return _dm_safe_prod3(a, b, eh)
    end
    isfinite(h) || return 0.0
    sgn = (a < 0.0) ⊻ (b < 0.0) ? -1.0 : 1.0
    return sgn * exp(log(abs(a)) + log(abs(b)) - h)
end

# R24-M8: Complementary binomial PMF & derivative for large hazard h (where 1 - exp(-h) == 1.0
# in Float64, while q = exp(-h) > 0 preserves exact escape probability).
@inline function _binom_pmf_and_dp_hazard(n::Int, k::Int, h::Float64)::Tuple{Float64, Float64}
    if h <= 0.0
        return _binom_pmf_and_dp(n, k, 0.0)
    elseif h < 1.0
        return _binom_pmf_and_dp(n, k, -expm1(-h))
    else
        q = exp(-h)
        pmf, dq = _binom_pmf_and_dp(n, n - k, q)
        return (pmf, -dq)
    end
end

# R24-M11: Mantissa-exponent representation of a * b * exp(-h) for overflow-free fork weights
@inline function _dm_me_norm(v::Float64, e::Int)::Tuple{Float64, Int}
    (v == 0.0 || !isfinite(v)) && return (v, 0)
    m, ex = frexp(v)
    return (m, e + ex)
end
@inline function _dm_me_add(v1::Float64, e1::Int, v2::Float64, e2::Int)::Tuple{Float64, Int}
    v1 == 0.0 && return _dm_me_norm(v2, e2)
    v2 == 0.0 && return _dm_me_norm(v1, e1)
    v1, e1 = _dm_me_norm(v1, e1)
    v2, e2 = _dm_me_norm(v2, e2)
    (!isfinite(v1) || !isfinite(v2)) && return (v1 + v2, 0)
    if e1 >= e2
        de = e2 - e1
        s = de < -60 ? v1 : (v1 + ldexp(v2, de))
        return _dm_me_norm(s, e1)
    else
        de = e1 - e2
        s = de < -60 ? v2 : (v2 + ldexp(v1, de))
        return _dm_me_norm(s, e2)
    end
end
@inline function _dm_me_exp_prod(a::Float64, b::Float64, h::Float64)::Tuple{Float64, Int}
    (a == 0.0 || b == 0.0 || !isfinite(h)) && return (0.0, 0)
    # R25-H1: exp(-h) for h > 2500 is < 2^-3600, strictly below Float64 range even against floatmax^2
    h > 2500.0 && return (0.0, 0)
    ma, ea = frexp(a); mb, eb = frexp(b)
    eh = floor(Int, -h / log(2.0))
    mh = exp(-h - Float64(eh) * log(2.0))
    return _dm_me_norm(ma * mb * mh, ea + eb + eh)
end

"""
    build_discrete_sir_oracle(S0::Int, I0::Int, β::Real, γ::Real;
                              N::Int = S0 + I0, dt::Real = 1.0) -> ExactDiscreteOracle

Build an exact synchronous discrete-time binomial SIR transition matrix `P`
(`p_I = 1 - exp(-β * I * dt / N)`, `p_R = 1 - exp(-γ * dt)`) and exact analytical
derivative matrices `∂P / ∂β`, `∂P / ∂γ` over all states `(S, I, R)` with
`S + I + R = N` and `S <= S0`.
"""
function build_discrete_sir_oracle(S0::Int, I0::Int, β::Real, γ::Real;
                                   N::Int = S0 + I0, dt::Real = 1.0,
                                   max_states::Int = 5000)::ExactDiscreteOracle
    βf, γf, dtf = Float64(β), Float64(γ), Float64(dt)
    (S0 >= 0 && I0 >= 0 && N >= S0 + I0 && isfinite(βf) && βf >= 0.0 &&
     isfinite(γf) && γf >= 0.0 && isfinite(dtf) && dtf > 0.0 && max_states >= 1) ||
        throw(ArgumentError("Invalid parameters for build_discrete_sir_oracle."))
    R0_init = N - S0 - I0
    est_states = (Int128(S0) + 1) * (Int128(S0) + 2 * Int128(I0) + 2) ÷ 2
    est_states <= Int128(max_states) ||
        throw(ArgumentError("build_discrete_sir_oracle: state space size $est_states exceeds max_states = $max_states; pass a larger `max_states` if intended."))

    states = Tuple{Int, Int, Int}[]
    state_index = Dict{Tuple{Int, Int, Int}, Int}()
    for s in 0:S0
        for i in 0:(S0 + I0 - s)
            r = N - s - i
            r >= R0_init || continue
            st = (s, i, r)
            push!(states, st)
            state_index[st] = length(states)
        end
    end

    n_st = length(states)
    P = zeros(Float64, n_st, n_st)
    dP_β = zeros(Float64, n_st, n_st)
    dP_γ = zeros(Float64, n_st, n_st)

    hR = γf * dtf
    dpR_dγ = _dm_safe_exp_prod(dtf, 1.0, hR)

    for (idx, (s, i, r)) in enumerate(states)
        hI = (N > 0 && i > 0) ? _dm_safe_prod3(βf, dtf, Float64(i) / Float64(N)) : 0.0
        dpI_dβ = (N > 0 && i > 0) ? _dm_safe_exp_prod(Float64(i) / Float64(N), dtf, hI) : 0.0
        for c in 0:s
            pc, dpc_dpI = _binom_pmf_and_dp_hazard(s, c, hI)
            for d in 0:i
                pd, dpd_dpR = _binom_pmf_and_dp_hazard(i, d, hR)
                jdx = state_index[(s - c, i + c - d, r + d)]
                P[idx, jdx] += pc * pd
                dP_β[idx, jdx] += _dm_safe_prod3(dpc_dpI, dpI_dβ, pd)
                dP_γ[idx, jdx] += _dm_safe_prod3(pc, dpd_dpR, dpR_dγ)
            end
        end
    end

    init_idx = state_index[(S0, I0, R0_init)]
    return ExactDiscreteOracle(states, state_index, P,
                               Dict(:β => dP_β, :γ => dP_γ), init_idx, dtf)
end

"""
    discrete_oracle_propagate(oracle::ExactDiscreteOracle, K::Int;
                              param::Union{Nothing, Symbol} = nothing,
                              f = nothing) -> NamedTuple

Propagate the exact state distribution `μ_K = μ_0 * P^K` and, when `param` is
specified, the exact sensitivity recursion `μ̇_{k+1} = μ̇_k * P + μ_k * Ṗ`.

If `f` is provided (callable `(S, I, R) -> Real` or vector of length `n_states`),
also returns exact `expectation = dot(μ_K, fv)` and `gradient = dot(μ̇_K, fv)`.
"""
function discrete_oracle_propagate(oracle::ExactDiscreteOracle, K::Int;
                                   param::Union{Nothing, Symbol} = nothing,
                                   f = nothing)
    K >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    n = length(oracle.states)
    μ = zeros(Float64, n)
    μ[oracle.initial_index] = 1.0
    dμ = param === nothing ? nothing : zeros(Float64, n)
    dP = if param !== nothing
        haskey(oracle.dP, param) || throw(ArgumentError("Unknown param :$param; available $(collect(keys(oracle.dP)))."))
        oracle.dP[param]
    else
        nothing
    end

    P = oracle.P
    for _ in 1:K
        if dμ !== nothing
            dμ = vec(dμ' * P) .+ vec(μ' * dP)
        end
        μ = vec(μ' * P)
    end

    if f === nothing
        return (pmf = μ, dpmf = dμ, expectation = nothing, gradient = nothing)
    end
    fv = if f isa AbstractVector
        Float64.(f)
    else
        st1 = oracle.states[1]
        if applicable(f, st1)
            Float64[Float64(f(st)) for st in oracle.states]
        else
            Float64[Float64(f(st...)) for st in oracle.states]
        end
    end
    length(fv) == n || throw(ArgumentError("f length mismatch."))
    exp_val = LinearAlgebra.dot(μ, fv)
    grad_val = dμ === nothing ? nothing : LinearAlgebra.dot(dμ, fv)
    return (pmf = μ, dpmf = dμ, expectation = exp_val, gradient = grad_val)
end

# ---------------------------------------------------------------------------
# 2. Exact Discrete Stochastic Differentiation (§9.1 - §9.3)
# ---------------------------------------------------------------------------

"""
    discrete_boundary_gradient(p_vec::AbstractVector{<:Real},
                               dp_vec::AbstractVector{<:Real},
                               L_vec::AbstractVector{<:Real};
                               dL_vec = nothing) -> NamedTuple

Exact single-episode discrete boundary sensitivity formula (`§9.1`):
for prescribed step exit probabilities `p_1..p_K`, derivatives `dp_1..dp_K`, and
exit-day outcomes `L_1..L_K` plus no-exit outcome `L_{K+1}`:

```text
J  = ∑_{k=1}^K (e^{-H_{k-1}} - e^{-H_k}) L_k + e^{-H_K} L_{K+1}
∇J = ∑_{k=1}^{K+1} p_k^* ∇L_k + ∑_{k=1}^K e^{-H_k} (∇H_k) (L_k - L_{k+1})
```

where `H_k = ∑_{j=1}^k -log(1 - p_j)` and `∇H_k = ∑_{j=1}^k dp_j / (1 - p_j)`.
Returns `(value, gradient, probs, boundary_terms, H, dH)`.
"""
function discrete_boundary_gradient(p_vec::AbstractVector{<:Real},
                                    dp_vec::AbstractVector{<:Real},
                                    L_vec::AbstractVector{<:Real};
                                    dL_vec = nothing)
    K = length(p_vec)
    length(dp_vec) == K || throw(ArgumentError("dp_vec length must equal length(p_vec)."))
    length(L_vec) == K + 1 || throw(ArgumentError("L_vec must have length K + 1 (days 1..K plus escape K+1)."))
    dL = dL_vec === nothing ? zeros(Float64, K + 1) : Float64.(collect(dL_vec))
    length(dL) == K + 1 || throw(ArgumentError("dL_vec must have length K + 1."))

    H = zeros(Float64, K + 1)   # H[k+1] = H_k (H[1] = 0)
    dH = zeros(Float64, K + 1)
    # R24-M9: Exact division-free product recurrence for S_k = ∏_{j=1}^k (1 - p_j) and
    # -dS_k = exp(-H_k) * dH_k so near-1 probabilities never overflow dp / (1 - p).
    S_surv = Vector{Float64}(undef, K + 1)
    neg_dS = Vector{Float64}(undef, K + 1)
    S_surv[1] = 1.0
    neg_dS[1] = 0.0
    for k in 1:K
        pk = Float64(p_vec[k])
        (0.0 <= pk < 1.0) || throw(DomainError(pk, "discrete_boundary_gradient requires interior p_k ∈ [0, 1)."))
        om = 1.0 - pk
        dpk = Float64(dp_vec[k])
        H[k + 1] = H[k] - log1p(-pk)
        dH[k + 1] = dH[k] + dpk / om
        S_surv[k + 1] = S_surv[k] * om
        neg_dS[k + 1] = neg_dS[k] * om + S_surv[k] * dpk
    end

    probs = Vector{Float64}(undef, K + 1)
    for k in 1:K
        probs[k] = S_surv[k] * Float64(p_vec[k])
    end
    probs[K + 1] = S_surv[K + 1]

    val = sum(probs[k] * Float64(L_vec[k]) for k in 1:(K + 1))
    bterms = Vector{Float64}(undef, K)
    for k in 1:K
        w_k = neg_dS[k + 1]
        if w_k == 0.0
            bterms[k] = 0.0
        else
            lk = Float64(L_vec[k])
            lk1 = Float64(L_vec[k + 1])
            dL_k = lk - lk1
            bterms[k] = isfinite(dL_k) ? (w_k * dL_k) : ldexp(w_k * (0.5 * lk - 0.5 * lk1), 1)
        end
    end
    grad = sum(probs[k] * dL[k] for k in 1:(K + 1)) + sum(bterms)
    return (value = val, gradient = grad, probs = probs,
            boundary_terms = bterms, H = H[2:end], dH = dH[2:end])
end

"""
    discrete_score_gradient(S0::Int, I0::Int, β::Real, γ::Real, K::Int;
                            param::Symbol = :β, N::Int = S0 + I0, dt::Real = 1.0,
                            f = st -> Float64(S0 - st[1]),
                            n_replicates::Int = 4000, seed::Integer = 1,
                            control_variate::Bool = true) -> GradientEstimate

Unbiased complete-path score-function gradient estimator (`§9.3`) for synchronous
discrete-time binomial SIR over `K` steps, using the exact per-step Binomial score
`∂/∂θ [log Bin(c_k; S_k, p_I) + log Bin(d_k; I_k, p_R)]`.
"""
function discrete_score_gradient(S0::Int, I0::Int, β::Real, γ::Real, K::Int;
                                 param::Symbol = :β,
                                 N::Int = S0 + I0,
                                 dt::Real = 1.0,
                                 f = st -> Float64(S0 - st[1]),
                                 n_replicates::Int = 4000,
                                 seed::Integer = 1,
                                 control_variate::Bool = true)::GradientEstimate
    t0 = time()
    (param === :β || param === :γ) || throw(ArgumentError("param must be :β or :γ."))
    βf, γf, dtf = Float64(β), Float64(γ), Float64(dt)
    (S0 >= 0 && I0 >= 0 && K >= 0 && isfinite(βf) && βf >= 0.0 &&
     isfinite(γf) && γf >= 0.0 && isfinite(dtf) && dtf > 0.0 && N >= 1 && N >= S0 + I0 && n_replicates >= 1) ||
        throw(ArgumentError("Invalid arguments for discrete_score_gradient."))
    if param === :β && (βf <= 0.0)
        throw(DomainError(βf, "discrete_score_gradient is singular at the support-changing boundary β = 0 (p_I = 0); use discrete_weak_derivative_gradient or discrete_boundary_gradient."))
    end
    pR = -expm1(-γf * dtf)
    if param === :γ && γf <= 0.0
        throw(DomainError(γf, "discrete_score_gradient is singular at the recovery probability boundary γ = 0 (p_R = 0); use discrete_weak_derivative_gradient or discrete_boundary_gradient."))
    end
    exp_neg_γdt = exp(-γf * dtf)
    R0_init = N - S0 - I0

    vals = Vector{Float64}(undef, n_replicates)
    scores = Vector{Float64}(undef, n_replicates)

    for r in 1:n_replicates
        rng = Random.Xoshiro((seed % UInt64) * 0x9e3779b97f4a7c15 + UInt64(r))
        s, i, rec = S0, I0, R0_init
        sc = 0.0
        for _ in 1:K
            hI = i > 0 ? _dm_safe_prod3(βf, dtf, Float64(i) / Float64(N)) : 0.0
            pI = -expm1(-hI)
            c = (s > 0 && pI > 0.0) ? rand(rng, Distributions.Binomial(s, pI)) : 0
            d = (i > 0 && pR > 0.0) ? rand(rng, Distributions.Binomial(i, pR)) : 0
            if param === :β && s > 0 && i > 0
                # Exact algebraic cancellation of exp(-hI) / (1 - pI) == 1 avoids precision loss at large hI
                sc += (Float64(i) * (dtf / Float64(N))) * ((c == 0 ? 0.0 : (c * exp(-hI) / pI)) - Float64(s - c))
            elseif param === :γ && i > 0
                sc += dtf * ((d == 0 ? 0.0 : (d * exp_neg_γdt / pR)) - Float64(i - d))
            end
            s -= c
            i += c - d
            rec += d
        end
        vals[r] = Float64(f((s, i, rec)))
        scores[r] = sc
    end

    # R24-M10: Power-of-two scaled & shifted leave-one-out control variate baseline avoids
    # sum(vals) overflow, subnormal 1/max_av rounding, and cancellation on huge constant/near-constant objectives
    max_av = maximum(abs, vals)
    grads = Vector{Float64}(undef, n_replicates)
    if control_variate && n_replicates >= 2 && isfinite(max_av) && max_av > 0.0
        _, e_max = frexp(max_av)
        v0 = ldexp(vals[1], -e_max)
        dvs = Float64[ldexp(v, -e_max) - v0 for v in vals]
        sum_dvs = _exact_sum_f64(dvs)
        nm1 = Float64(n_replicates - 1)
        @inbounds for r in 1:n_replicates
            b_loo_s = (sum_dvs - dvs[r]) / nm1
            diff_s = dvs[r] - b_loo_s
            sc_r = scores[r]
            if diff_s == 0.0 || sc_r == 0.0
                grads[r] = 0.0
            else
                # R27-L4: Incorporate score before restoring exponent so huge diffs × tiny scores never overflow
                md, ed = frexp(diff_s)
                ms, es = frexp(sc_r)
                grads[r] = ldexp(md * ms, ed + es + e_max)
            end
        end
    else
        @inbounds for r in 1:n_replicates
            diff_v = (control_variate && n_replicates >= 2 && max_av == 0.0) ? 0.0 : vals[r]
            grads[r] = diff_v == 0.0 ? 0.0 : (diff_v * scores[r])
        end
    end
    return _make_gradient_estimate(param, :discrete_score, vals, grads, t0)
end

# Comonotonically coupled Binomial draw pair (maximal positive correlation via shared Uniform)
@inline function _coupled_binomial_pair(n1::Int, p1::Float64, n2::Int, p2::Float64,
                                        rng::AbstractRNG)::Tuple{Int, Int}
    u = clamp(rand(rng), 1e-15, 1.0 - 1e-15)
    c1 = (n1 > 0 && p1 > 0.0) ? (p1 >= 1.0 ? n1 : Int(Distributions.quantile(Distributions.Binomial(n1, p1), u))) : 0
    c2 = (n2 > 0 && p2 > 0.0) ? (p2 >= 1.0 ? n2 : Int(Distributions.quantile(Distributions.Binomial(n2, p2), u))) : 0
    return (c1, c2)
end

"""
    discrete_weak_derivative_gradient(S0::Int, I0::Int, β::Real, γ::Real, K::Int;
                                      param::Symbol = :β, N::Int = S0 + I0, dt::Real = 1.0,
                                      f = st -> Float64(S0 - st[1]),
                                      n_replicates::Int = 2000, seed::Integer = 1) -> GradientEstimate

Strictly unbiased **Local Weak Derivative** (signed-row / forced-transition
alternative-path) gradient estimator (`§9.2`) for synchronous discrete-time binomial
SIR over `K` steps.

Uses the exact Binomial weak-derivative identity
`∂/∂p Bin(S, p) = S * (Bin(S - 1, p) + 1 - Bin(S - 1, p))`:
1. Simulates a base trajectory and records per-step weak-derivative weights
   `w_k = S_k * ∂p_I/∂β` (for `:β`) or `w_k = I_k * ∂p_R/∂γ` (for `:γ`).
2. Samples a single fork step `k*` proportional to `|w_k|`, draws the shared
   remaining transitions once, forks into paired states `(X^+, X^-)` differing by
   one agent, and propagates both futures comonotonically to step `K`.

Zero finite-difference step-size bias for any bounded (including discontinuous)
terminal functional `f((S, I, R))`.
"""
function discrete_weak_derivative_gradient(S0::Int, I0::Int, β::Real, γ::Real, K::Int;
                                           param::Symbol = :β,
                                           N::Int = S0 + I0,
                                           dt::Real = 1.0,
                                           f = st -> Float64(S0 - st[1]),
                                           n_replicates::Int = 2000,
                                           seed::Integer = 1)::GradientEstimate
    t0 = time()
    (param === :β || param === :γ) || throw(ArgumentError("param must be :β or :γ."))
    (S0 >= 0 && I0 >= 0 && N >= S0 + I0 && N >= 1) ||
        throw(ArgumentError("Require S0 >= 0, I0 >= 0, and N >= max(1, S0 + I0); got S0=$S0, I0=$I0, N=$N."))
    K >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    n_replicates >= 1 || throw(ArgumentError("n_replicates must be >= 1; got $n_replicates."))
    βf, γf, dtf = Float64(β), Float64(γ), Float64(dt)
    (isfinite(βf) && βf >= 0.0 && isfinite(γf) && γf >= 0.0 && isfinite(dtf) && dtf > 0.0) ||
        throw(ArgumentError("Require finite β >= 0, γ >= 0, and dt > 0."))
    pR = -expm1(-γf * dtf)
    R0_init = N - S0 - I0

    vals = Vector{Float64}(undef, n_replicates)
    grads = Vector{Float64}(undef, n_replicates)
    st_hist = Vector{Tuple{Int, Int, Int}}(undef, K)
    wm_hist = Vector{Float64}(undef, K)
    we_hist = Vector{Int}(undef, K)

    for r in 1:n_replicates
        rng = Random.Xoshiro((seed % UInt64) * 0xbf58476d1ce4e5b9 + UInt64(r))
        s, i, rec = S0, I0, R0_init
        Wt_m, Wt_e = 0.0, 0
        for k in 1:K
            st_hist[k] = (s, i, rec)
            hI = i > 0 ? _dm_safe_prod3(βf, dtf, Float64(i) / Float64(N)) : 0.0
            pI = -expm1(-hI)
            # R24-M11: Exponent-scaled fork weights prevent overflow when dt is huge
            wkm, wke = if param === :β
                (s > 0 && i > 0) ? _dm_me_exp_prod(Float64(s) * (Float64(i) / Float64(N)), dtf, hI) : (0.0, 0)
            else
                i > 0 ? _dm_me_exp_prod(Float64(i), dtf, γf * dtf) : (0.0, 0)
            end
            wm_hist[k] = wkm
            we_hist[k] = wke
            if wkm != 0.0
                Wt_m, Wt_e = _dm_me_add(Wt_m, Wt_e, abs(wkm), wke)
            end

            c = (s > 0 && pI > 0.0) ? rand(rng, Distributions.Binomial(s, pI)) : 0
            d = (i > 0 && pR > 0.0) ? rand(rng, Distributions.Binomial(i, pR)) : 0
            s -= c
            i += c - d
            rec += d
        end
        vals[r] = Float64(f((s, i, rec)))

        if Wt_m <= 0.0
            grads[r] = 0.0
            continue
        end

        # Importance-sample a single fork step k* proportional to |w_k| using exponent-normalized weights
        pick = rand(rng) * Wt_m
        acc = 0.0
        k_star = 0
        last_k = 0
        for k in 1:K
            wkm = wm_hist[k]
            wkm == 0.0 && continue
            last_k = k
            acc += ldexp(abs(wkm), we_hist[k] - Wt_e)
            if pick <= acc
                k_star = k
                break
            end
        end
        if k_star == 0
            if last_k == 0
                grads[r] = 0.0
                continue
            end
            k_star = last_k
        end

        sk, ik, rk = st_hist[k_star]
        hI = ik > 0 ? _dm_safe_prod3(βf, dtf, Float64(ik) / Float64(N)) : 0.0
        pI = -expm1(-hI)
        sgn = wm_hist[k_star] >= 0.0 ? 1.0 : -1.0

        # Exact single-agent fork at step k_star (other agents shared identically!)
        if param === :β
            c_rem = (sk - 1 > 0 && pI > 0.0) ? rand(rng, Distributions.Binomial(sk - 1, pI)) : 0
            d_sh  = (ik > 0 && pR > 0.0) ? rand(rng, Distributions.Binomial(ik, pR)) : 0
            sp, ip, rp = sk - (c_rem + 1), ik + (c_rem + 1) - d_sh, rk + d_sh
            sm, im, rm = sk - c_rem,       ik + c_rem       - d_sh, rk + d_sh
        else
            c_sh  = (sk > 0 && pI > 0.0) ? rand(rng, Distributions.Binomial(sk, pI)) : 0
            d_rem = (ik - 1 > 0 && pR > 0.0) ? rand(rng, Distributions.Binomial(ik - 1, pR)) : 0
            sp, ip, rp = sk - c_sh, ik + c_sh - (d_rem + 1), rk + (d_rem + 1)
            sm, im, rm = sk - c_sh, ik + c_sh - d_rem,       rk + d_rem
        end

        # Propagate (X^+, X^-) comonotonically from k_star + 1 to K
        for _ in (k_star + 1):K
            pIp = ip > 0 ? -expm1(-_dm_safe_prod3(βf, dtf, Float64(ip) / Float64(N))) : 0.0
            pIm = im > 0 ? -expm1(-_dm_safe_prod3(βf, dtf, Float64(im) / Float64(N))) : 0.0
            cp, cm = _coupled_binomial_pair(sp, pIp, sm, pIm, rng)
            dp, dm = _coupled_binomial_pair(ip, pR,  im, pR,  rng)
            sp -= cp; ip += cp - dp; rp += dp
            sm -= cm; im += cm - dm; rm += dm
        end

        fp_val = Float64(f((sp, ip, rp)))
        fm_val = Float64(f((sm, im, rm)))
        df_val = fp_val - fm_val
        if df_val == 0.0
            grads[r] = 0.0
        elseif isfinite(df_val)
            mdf, edf = frexp(df_val)
            grads[r] = ldexp((Wt_m * sgn) * mdf, Wt_e + edf)
        elseif isfinite(fp_val) && isfinite(fm_val)
            # R26-L3: Opposite-sign large outcomes overflow fp - fm before multiplying small weight
            df_half = 0.5 * fp_val - 0.5 * fm_val
            mdf, edf = frexp(df_half)
            grads[r] = ldexp((Wt_m * sgn) * mdf, Wt_e + edf + 1)
        else
            grads[r] = (Wt_m == 0.0) ? 0.0 : (ldexp(Wt_m * sgn, Wt_e) * df_val)
        end
    end

    return _make_gradient_estimate(param, :discrete_weak_derivative, vals, grads, t0)
end

# ---------------------------------------------------------------------------
# 3. Truncated Exponential, Mutually Exclusive Competing Exits & Episode MCMC
# ---------------------------------------------------------------------------

"""
    draw_truncated_exp(a::Real, b::Real, rng::AbstractRNG) -> Float64

Sample exactly from a unit exponential `Q ~ Exp(1)` conditioned on `a < Q <= b`
using cancellation-free `-expm1` and `log1p` (`§8`). When `b == Inf`, draws the
exact memoryless right-censored residual `a + Exp(1)`.
"""
function draw_truncated_exp(a::Real, b::Real, rng::AbstractRNG)::Float64
    af, bf = Float64(a), Float64(b)
    (af >= 0.0 && bf > af) || throw(ArgumentError("Requires 0 <= a < b; got ($a, $b)."))
    u = clamp(rand(rng), 1e-15, 1.0 - 1e-15)
    if isinf(bf)
        q_raw = af - log1p(-u)
        return q_raw > af ? q_raw : nextfloat(af)
    end
    w = bf - af
    # Q = a - log(1 - u * (1 - exp(-w))) = a - log1p(u * expm1(-w))
    q_raw = af - log1p(u * expm1(-w))
    return q_raw > af ? min(q_raw, bf) : min(nextfloat(af), bf)
end

"""
    discrete_competing_exit(probs::AbstractVector{<:Real}, q_thresh::Real,
                            u_mark::Real) -> NamedTuple

Exact discrete competing-risks transition for mutually exclusive destination
probabilities `probs = [p_1, ..., p_M]` with `p_tot = sum(probs) <= 1` (`§4`):
uses total exit hazard `h = -log1p(-p_tot)` against residual threshold `q_thresh`
and selects destination `j` with probability `p_j / p_tot` via `u_mark ∈ (0, 1)`.
Returns `(exited::Bool, dest::Int, residual::Float64, h_tot::Float64)`.
"""
function discrete_competing_exit(probs::AbstractVector{<:Real},
                                 q_thresh::Real,
                                 u_mark::Real)
    p_vals = Vector{Float64}(undef, length(probs))
    p_max = 0.0
    @inbounds for (j, p) in enumerate(probs)
        pf = Float64(p)
        (0.0 <= pf <= 1.0) || throw(DomainError(pf, "Each probability must lie in [0, 1]."))
        p_vals[j] = pf
        pf > p_max && (p_max = pf)
    end
    # R27-L5: Correctly rounded sum preserves tiny probabilities summing to exactly 1.0
    ptot = _exact_sum_f64(p_vals)
    ptot <= 1.0 + 1e-12 || throw(DomainError(ptot, "Mutually exclusive probabilities sum to $ptot > 1."))
    ptot = min(ptot, 1.0)
    qf = Float64(q_thresh)
    qf > 0.0 || throw(DomainError(qf, "q_thresh must be > 0."))
    um = Float64(u_mark)
    (0.0 <= um <= 1.0) || throw(DomainError(um, "u_mark must lie in [0, 1]."))
    if ptot == 0.0
        return (exited = false, dest = 0, residual = qf, h_tot = 0.0)
    end
    htot = ptot == 1.0 ? Inf : -log1p(-ptot)
    if ptot == 1.0 || qf <= htot
        # R24-M12: Max-normalize probabilities before categorical selection to eliminate subnormal quantization bias
        ptot_s = 0.0
        for p in probs
            pf = Float64(p)
            pf > 0.0 && (ptot_s += pf / p_max)
        end
        target = um * ptot_s
        acc = 0.0
        dest = 0
        last_pos = 0
        for j in eachindex(probs)
            pj = Float64(probs[j])
            pj > 0.0 || continue
            last_pos = j
            acc += pj / p_max
            if target < acc
                dest = j
                break
            end
        end
        dest == 0 && (dest = last_pos)
        return (exited = true, dest = dest, residual = 0.0, h_tot = htot)
    else
        return (exited = false, dest = 0, residual = qf - htot, h_tot = htot)
    end
end

"""
    discrete_episode_mcmc(prob::SellkeProblem, priors, obs_model, obs_data;
                          dt = 1.0, n_samples = 300, burnin = 100,
                          pcn_rho = 0.90, proposal_scale = 0.25,
                          seed = 1, kwargs...) -> NCPInferenceResult

Native discrete-time episode-based non-centered MCMC (`§8.1`): simulates
`SellkeDiscrete(; dt = dt, hazard_mode = hazard_mode, within_step = within_step)`
(defaulting to `within_step = :ordered` so all step events follow a fixed deterministic
ordering) from a parameter-independent `GaussianSellkeNoise` episode tape `z ~ N(0, I_D)`
and alternates prior-reversible preconditioned Crank–Nicolson (pCN) proposals
`z' = ρ z + √(1 - ρ²) ν` on the episode tape with adaptive non-centered parameter updates on `θ`.
"""
function discrete_episode_mcmc(prob::SellkeProblem,
                               priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                               loglik_fn::Function;
                               dt::Real = 1.0,
                               hazard_mode::Symbol = :exp_survival,
                               within_step::Symbol = :ordered,
                               n_samples::Integer = 300,
                               burnin::Integer = 100,
                               thin::Integer = 1,
                               pcn_rho::Real = 0.90,
                               proposal_scale::Real = 0.25,
                               latent_dim = :auto,
                               seed::Integer = 1,
                               init_params = nothing,
                               allow_frozen_fallback::Bool = false,
                               kwargs...)::NCPInferenceResult
    ns = Int(n_samples)
    nb = Int(burnin)
    th = max(1, Int(thin))
    np = length(priors)
    (ns >= 4 && nb >= 0 && np >= 1) ||
        throw(ArgumentError("discrete_episode_mcmc requires n_samples >= 4, burnin >= 0, and >= 1 prior."))
    ρ = Float64(pcn_rho)
    (0.0 <= ρ < 1.0) || throw(ArgumentError("pcn_rho must lie in [0, 1); got $pcn_rho."))
    sρ = sqrt(1.0 - ρ * ρ)

    p_names = Symbol[first(pr) for pr in priors]
    allunique(p_names) || throw(ArgumentError("Duplicate parameter names in `priors`: $p_names."))
    p_dists = UnivariateDistribution[last(pr) for pr in priors]
    bijs = [_make_bijection(d) for d in p_dists]
    rng = Random.Xoshiro((seed % UInt64) ⊻ 0x94d049bb133111eb)
    alg = SellkeDiscrete(; dt = Float64(dt), hazard_mode = hazard_mode, within_step = within_step)
    prob_ref = _make_prior_ref_prob(prob, p_names, p_dists)

    dims = if latent_dim === :auto
        gaussian_noise_dim(prob_ref)
    elseif latent_dim isa NamedTuple
        latent_dim
    else
        d_int = Int(latent_dim)
        (n_thresh = d_int ÷ 2, n_dwell = d_int - d_int ÷ 2, total_dim = d_int)
    end
    _validate_gaussian_lane_census!(prob_ref, alg, dims, seed;
                                    allow_frozen_fallback = allow_frozen_fallback, kwargs...)
    D = dims.total_dim
    fb_noise = SellkeNoise(seed, 1)
    p_pairs = Vector{Pair{Symbol, Float64}}(undef, np)

    @inline function eval_ll(θ::Vector{Float64}, z::Vector{Float64})::Float64
        for j in 1:np
            p_pairs[j] = p_names[j] => θ[j]
        end
        pr = SciMLBase.remake(prob; p = p_pairs)
        gn = GaussianSellkeNoise(z, dims; fallback = fb_noise, strict = !allow_frozen_fallback)
        sol = SciMLBase.solve(pr, alg; noise = gn, kwargs...)
        if sol.retcode !== SciMLBase.ReturnCode.Success
            throw(ErrorException("discrete_episode_mcmc: simulation terminated early with retcode $(sol.retcode); increase `maxevents` or check parameter priors."))
        end
        ll = Float64(loglik_fn(sol))
        return isfinite(ll) ? ll : -Inf
    end

    @inline function eval_lp_jac(η::Vector{Float64})
        θ = Vector{Float64}(undef, np)
        lp = 0.0
        lj = 0.0
        for j in 1:np
            xj, jval = _from_unconstrained(bijs[j], η[j])
            θ[j] = xj
            lp += Float64(Distributions.logpdf(p_dists[j], xj))
            lj += jval
        end
        return (θ, lp, lj)
    end

    θ_cur = init_params !== nothing ? Float64[Float64(init_params[j]) for j in 1:np] :
            Float64[_prior_init_point(d) for d in p_dists]
    η_cur = [_to_unconstrained(bijs[j], θ_cur[j]) for j in 1:np]
    θ_cur, lp_cur, lj_cur = eval_lp_jac(η_cur)
    if !(isfinite(lp_cur) && isfinite(lj_cur))
        init_params !== nothing &&
            throw(ArgumentError("`discrete_episode_mcmc`: `init_params` has zero prior density or non-finite log-Jacobian (lp=$lp_cur, lj=$lj_cur)."))
        found_p = false
        for _ in 1:64
            θ_try = Float64[Float64(rand(rng, d)) for d in p_dists]
            η_try = [_to_unconstrained(bijs[j], θ_try[j]) for j in 1:np]
            θ_c, lp_c, lj_c = eval_lp_jac(η_try)
            if isfinite(lp_c) && isfinite(lj_c)
                η_cur = η_try; θ_cur = θ_c; lp_cur = lp_c; lj_cur = lj_c
                found_p = true
                break
            end
        end
        found_p || throw(ArgumentError("`discrete_episode_mcmc`: could not find finite initial log-prior density."))
    end
    z_cur = randn(rng, D)
    ll_cur = eval_ll(θ_cur, z_cur)
    for _ in 1:40
        isfinite(ll_cur) && break
        z_cur = randn(rng, D)
        ll_cur = eval_ll(θ_cur, z_cur)
    end
    isfinite(ll_cur) || throw(ArgumentError("Could not find finite initial observation log-likelihood."))

    step = fill(Float64(proposal_scale), np)
    z_prop = Vector{Float64}(undef, D)
    n_prop = 0
    n_acc = 0
    n_z_acc = 0
    total_iters = nb + ns * th
    samples = Matrix{Float64}(undef, ns, np)
    logliks = Vector{Float64}(undef, ns)
    logpriors = Vector{Float64}(undef, ns)
    keep_idx = 0

    for it in 1:total_iters
        # 1. Prior-reversible pCN update on episode tape z | (θ, y_obs)
        @inbounds for d in 1:D
            z_prop[d] = ρ * z_cur[d] + sρ * randn(rng)
        end
        ll_z = eval_ll(θ_cur, z_prop)
        if isfinite(ll_z) && log(rand(rng)) < (ll_z - ll_cur)
            copyto!(z_cur, z_prop)
            ll_cur = ll_z
            it > nb && (n_z_acc += 1)
        end

        # 2. Non-centered MH update on θ | (z_cur, y_obs)
        η_prop = copy(η_cur)
        for j in 1:np
            η_prop[j] += step[j] * randn(rng)
        end
        θ_prop, lp_prop, lj_prop = eval_lp_jac(η_prop)
        it > nb && (n_prop += 1)
        acc = false
        if isfinite(lp_prop)
            ll_prop = eval_ll(θ_prop, z_cur)
            # R26-H10 / R27-M8: Difference each log-density term separately and accept valid +Inf finite improvements
            log_α = _safe_mh_log_alpha(ll_prop, ll_cur, lp_prop, lp_cur, lj_prop, lj_cur)
            if isfinite(ll_prop) && !isnan(log_α) && log(rand(rng)) < log_α
                η_cur = η_prop
                θ_cur = θ_prop
                lp_cur = lp_prop
                lj_cur = lj_prop
                ll_cur = ll_prop
                it > nb && (n_acc += 1)
                acc = true
            end
        end
        if it <= nb
            adj = exp((acc ? 0.70 : -0.30) / sqrt(Float64(it) + 10.0))
            for j in 1:np
                step[j] = clamp(step[j] * adj, 1e-3, 3.0)
            end
        end

        if it > nb && ((it - nb) % th == 0)
            keep_idx += 1
            for j in 1:np
                samples[keep_idx, j] = θ_cur[j]
            end
            logliks[keep_idx] = ll_cur
            logpriors[keep_idx] = lp_cur
        end
    end

    post_iters = max(1, total_iters - nb)
    return _summarize_ncp(p_names, samples, logliks, logpriors,
                          n_acc / max(1, n_prop), n_z_acc / post_iters,
                          :discrete_episode_mcmc, NaN, Float64[], nothing)
end

function discrete_episode_mcmc(prob::SellkeProblem,
                               priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                               obs_model::AbstractObservationModel,
                               y_obs::AbstractVector{<:Real},
                               obs_times::AbstractVector{<:Real};
                               species = nothing, mode::Symbol = :incidence, kwargs...)::NCPInferenceResult
    ll_fn = _make_obs_ll_fn(obs_model, y_obs, obs_times; species = species, mode = mode)
    return discrete_episode_mcmc(prob, priors, ll_fn; kwargs...)
end

function discrete_episode_mcmc(prob::SellkeProblem,
                               priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}},
                               obs_model::AbstractObservationModel,
                               obs_data::NamedTuple;
                               species = nothing, mode::Symbol = :incidence, kwargs...)::NCPInferenceResult
    y_vec = hasproperty(obs_data, :counts) ? obs_data.counts :
            hasproperty(obs_data, :y) ? obs_data.y :
            throw(ArgumentError("obs_data NamedTuple must have a `:counts` (or `:y`) field."))
    ts = _resolve_obs_times(prob, obs_model, obs_data, y_vec, mode)
    return discrete_episode_mcmc(prob, priors, obs_model, y_vec, ts;
                                 species = species, mode = mode, kwargs...)
end

# ---------------------------------------------------------------------------
# 4. Hazard-Indexed Empirical Process: DKW-Massart Band & Fluctuation CLT (§7)
# ---------------------------------------------------------------------------

"""
    discrete_dkw_band(n_sus::Int; alpha::Real = 0.05) -> Float64

Exact finite-sample Massart (1990) Dvoretzky–Kiefer–Wolfowitz uniform confidence
band half-width `ε = sqrt(log(2 / α) / (2 n))` satisfying

```text
P( sup_k | S_k^n / n - exp(-H_k^n) | > ε ) <= α
```

for **any** endogenous cumulative hazard sequence `H_k^n` (since `S_k^n / n = 1 - F_n(H_k^n)`
holds pathwise; `Discrete_Sellke_Research_and_Implementation.md` §7).
"""
function discrete_dkw_band(n_sus::Int; alpha::Real = 0.05)::Float64
    (n_sus >= 1 && 0 < alpha < 1) ||
        throw(ArgumentError("Requires n_sus >= 1 and 0 < alpha < 1."))
    log_a = Float64(log(alpha))
    return sqrt((log(2.0) - log_a) / (2.0 * Float64(n_sus)))
end

"""
    verify_discrete_dkw_coverage(S0::Int, I0::Int, β::Real, γ::Real, K::Int;
                                 N::Int = S0 + I0, dt::Real = 1.0,
                                 alpha::Real = 0.05, n_replicates::Int = 500,
                                 seed::Integer = 1) -> NamedTuple

Empirically audit the exact pathwise DKW–Massart finite-population inequality
`sup_k |S_k / S0 - exp(-H_k)| <= ε_DKW` across `n_replicates` endogenous synchronous
discrete SIR epidemics. Returns `(epsilon, empirical_coverage, max_observed_sup_err,
mean_sup_err, nominal_coverage)`.
"""
function verify_discrete_dkw_coverage(S0::Int, I0::Int, β::Real, γ::Real, K::Int;
                                      N::Int = S0 + I0, dt::Real = 1.0,
                                      alpha::Real = 0.05,
                                      n_replicates::Int = 500,
                                      seed::Integer = 1)
    eps_dkw = discrete_dkw_band(S0; alpha = alpha)
    βf, γf, dtf = Float64(β), Float64(γ), Float64(dt)
    (I0 >= 0 && N >= S0 + I0 && K >= 0 && n_replicates >= 1 &&
     isfinite(βf) && βf >= 0.0 && isfinite(γf) && γf >= 0.0 && isfinite(dtf) && dtf > 0.0) ||
        throw(ArgumentError("Invalid arguments for verify_discrete_dkw_coverage."))
    pR = -expm1(-γf * dtf)

    sup_errs = Vector{Float64}(undef, n_replicates)
    covered = 0
    for r in 1:n_replicates
        rng = Random.Xoshiro((seed % UInt64) * 0x9e3779b97f4a7c15 + UInt64(r))
        s, i = S0, I0
        H = 0.0
        sup_e = 0.0
        for _ in 1:K
            hI = i > 0 ? _dm_safe_prod3(βf, dtf, Float64(i) / Float64(N)) : 0.0
            pI = -expm1(-hI)
            c = (s > 0 && pI > 0.0) ? rand(rng, Distributions.Binomial(s, pI)) : 0
            d = (i > 0 && pR > 0.0) ? rand(rng, Distributions.Binomial(i, pR)) : 0
            s -= c
            i += c - d
            H += hI
            err = abs(s / S0 - exp(-H))
            err > sup_e && (sup_e = err)
        end
        sup_errs[r] = sup_e
        sup_e <= eps_dkw && (covered += 1)
    end
    return (epsilon = eps_dkw,
            nominal_coverage = 1.0 - Float64(alpha),
            empirical_coverage = covered / n_replicates,
            mean_sup_err = sum(sup_errs) / n_replicates,
            max_observed_sup_err = maximum(sup_errs))
end

"""
    discrete_fluctuation_covariance(s0::Real, i0::Real, β::Real, γ::Real, K::Int;
                                    dt::Real = 1.0) -> NamedTuple

Exact limiting deterministic proportion trajectory `x_k = (s_k, i_k, r_k)` and
exact scaled Gaussian fluctuation covariance recursion (`§7.2`) for synchronous
discrete-time SIR:

```text
Z_{k+1} = DF(x_k) Z_k + ξ_{k+1},    Σ_{k+1} = DF(x_k) Σ_k DF(x_k)' + V(x_k),
```

where `Z_k = √N (x_k^N - x_k)` and
`V(x) = s p_I (1 - p_I) v_1 v_1' + i p_R (1 - p_R) v_2 v_2'`.
Returns `(steps, s, i, r, H, cov)` where `cov[k+1]` is the exact `3×3` matrix `Σ_k`.
"""
function discrete_fluctuation_covariance(s0::Real, i0::Real, β::Real, γ::Real, K::Int;
                                         dt::Real = 1.0)
    sf, i_f, βf, γf, dtf = Float64(s0), Float64(i0), Float64(β), Float64(γ), Float64(dt)
    (0.0 <= sf <= 1.0 && 0.0 <= i_f <= 1.0 && sf + i_f <= 1.0 + 1e-12 &&
     isfinite(βf) && βf >= 0.0 && isfinite(γf) && γf >= 0.0 && K >= 0 && isfinite(dtf) && dtf > 0.0) ||
        throw(ArgumentError("Invalid initial proportions, rates, or K/dt."))
    rf = max(0.0, 1.0 - sf - i_f)

    s_vec = Vector{Float64}(undef, K + 1)
    i_vec = Vector{Float64}(undef, K + 1)
    r_vec = Vector{Float64}(undef, K + 1)
    H_vec = Vector{Float64}(undef, K + 1)
    covs  = Vector{Matrix{Float64}}(undef, K + 1)

    s_vec[1] = sf; i_vec[1] = i_f; r_vec[1] = rf; H_vec[1] = 0.0
    Σ = zeros(Float64, 3, 3)
    covs[1] = copy(Σ)

    hR = γf * dtf
    q = -expm1(-hR)
    surv_q = exp(-hR)
    v1 = [-1.0, 1.0, 0.0]
    v2 = [0.0, -1.0, 1.0]
    V1 = v1 * v1'
    V2 = v2 * v2'

    for k in 1:K
        s = s_vec[k]; i = i_vec[k]; r = r_vec[k]
        hI = i > 0.0 ? _dm_safe_prod3(βf, dtf, i) : 0.0
        p = -expm1(-hI)
        surv_p = exp(-hI)
        dp_di = βf == 0.0 ? 0.0 : _dm_safe_exp_prod(βf, dtf, hI)
        s_dp_di = (s == 0.0 || dp_di == 0.0) ? 0.0 : (isfinite(dp_di) ? (s * dp_di) : _dm_safe_exp_prod(s * βf, dtf, hI))

        # Jacobian DF(x) of F(s, i, r) = (s * surv_p, i * surv_q + s * p, r + i * q)
        DF = [surv_p    -s_dp_di            0.0;
              p          surv_q + s_dp_di   0.0;
              0.0        q                  1.0]
        V = s * p * surv_p * V1 .+ i * q * surv_q * V2
        if all(iszero, Σ)
            Σ = copy(V)
        else
            # Skip zero entries in Σ so Inf * 0.0 never produces NaN when Σ has structural zeros
            tmp = zeros(Float64, 3, 3)
            @inbounds for a in 1:3, c in 1:3
                acc = 0.0
                for b in 1:3
                    (DF[a, b] == 0.0 || Σ[b, c] == 0.0) && continue
                    acc += DF[a, b] * Σ[b, c]
                end
                tmp[a, c] = acc
            end
            Σ_new = copy(V)
            @inbounds for a in 1:3, d in 1:3
                acc = 0.0
                for c in 1:3
                    (tmp[a, c] == 0.0 || DF[d, c] == 0.0) && continue
                    acc += tmp[a, c] * DF[d, c]
                end
                Σ_new[a, d] += acc
            end
            Σ = Σ_new
        end

        s_vec[k + 1] = s * surv_p
        i_vec[k + 1] = i * surv_q + s * p
        r_vec[k + 1] = r + i * q
        H_vec[k + 1] = H_vec[k] + hI
        covs[k + 1]  = copy(Σ)
    end

    return (steps = collect(0:K), s = s_vec, i = i_vec, r = r_vec, H = H_vec, cov = covs)
end

# ---------------------------------------------------------------------------
# 5. Discrete-Time Network SIR Cavity Marginalization (§10)
# ---------------------------------------------------------------------------

function _sim_discrete_net_sir(H_edge::Matrix{Float64}, h_rec::Vector{Float64},
                               init_infected::Vector{Int}, K::Int,
                               Q_vec::Vector{Float64}, D_vec::Vector{Float64};
                               clamped_node::Int = 0)
    N = length(h_rec)
    state = zeros(Int8, N)
    H_acc = zeros(Float64, N)
    R_acc = zeros(Float64, N)
    for j in init_infected
        j == clamped_node && continue
        state[j] = 1
    end
    nxt_state = copy(state)

    for _ in 1:K
        copyto!(nxt_state, state)
        for i in 1:N
            if state[i] == 0
                h_step = 0.0
                @inbounds for j in 1:N
                    if state[j] == 1 && j != i
                        h_step += H_edge[i, j]
                    end
                end
                H_acc[i] += h_step
                if i != clamped_node && H_acc[i] >= Q_vec[i]
                    nxt_state[i] = 1
                end
            elseif state[i] == 1
                R_acc[i] += h_rec[i]
                if R_acc[i] >= D_vec[i]
                    nxt_state[i] = 2
                end
            end
        end
        copyto!(state, nxt_state)
    end
    return (state = state, H = H_acc)
end

"""
    discrete_network_sir_cavity(P_edge::AbstractMatrix{<:Real},
                                p_rec::AbstractVector{<:Real},
                                init_infected::AbstractVector{<:Integer},
                                K::Int; n_replicates::Int = 1000,
                                seed::Integer = 1) -> CavityResult

Exact synchronous discrete-time network SIR cavity verification (`§10`):
`P_edge[i, j] ∈ [0, 1]` is the per-step transmission probability from infected
node `j` to susceptible node `i`, and `p_rec[j] ∈ [0, 1]` is node `j`'s per-step
recovery probability. Verifies the exact pathwise identity
`1{T_i <= K} == 1{Q_i <= H_{i,K}^{(-i)}}` and compares plain indicator Monte Carlo
against Rao–Blackwellized cavity marginalization `E[1 - exp(-H_{i,K}^{(-i)})]`.
"""
function discrete_network_sir_cavity(P_edge::AbstractMatrix{<:Real},
                                     p_rec::AbstractVector{<:Real},
                                     init_infected::AbstractVector{<:Integer},
                                     K::Int;
                                     n_replicates::Int = 1000,
                                     seed::Integer = 1)::CavityResult
    N = size(P_edge, 1)
    size(P_edge, 2) == N || throw(ArgumentError("P_edge must be square."))
    length(p_rec) == N || throw(ArgumentError("p_rec length != N."))
    K >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    n_replicates >= 1 || throw(ArgumentError("n_replicates must be >= 1; got $n_replicates."))
    all(x -> isfinite(Float64(x)) && 0.0 <= Float64(x) <= 1.0, P_edge) ||
        throw(ArgumentError("P_edge entries must lie in [0, 1]."))
    all(x -> isfinite(Float64(x)) && 0.0 <= Float64(x) <= 1.0, p_rec) ||
        throw(ArgumentError("p_rec entries must lie in [0, 1]."))
    H_edge = [reed_frost_rate(P_edge[i, j]) for i in 1:N, j in 1:N]
    h_rec  = [reed_frost_rate(p_rec[j]) for j in 1:N]
    init_vec = unique(Int.(collect(init_infected)))
    all(j -> 1 <= j <= N, init_vec) ||
        throw(BoundsError(1:N, "init_infected contains out-of-range node indices."))
    init_set = Set(init_vec)
    sus_nodes = [i for i in 1:N if !(i in init_set)]

    ind_mat = zeros(Float64, n_replicates, N)
    cav_mat = zeros(Float64, n_replicates, N)
    matches = 0
    total_checks = 0
    Q_vec = Vector{Float64}(undef, N)
    D_vec = Vector{Float64}(undef, N)

    for r in 1:n_replicates
        noise = SellkeNoise(seed, r)
        for i in 1:N
            Q_vec[i] = draw_exp(noise, LANE_Q_IND, i, 0, 1)
            D_vec[i] = draw_exp(noise, LANE_DWELL, i, 0, 1)
        end
        full_r = _sim_discrete_net_sir(H_edge, h_rec, init_vec, K, Q_vec, D_vec; clamped_node = 0)
        for i in sus_nodes
            was_inf = full_r.state[i] != 0
            ind_mat[r, i] = was_inf ? 1.0 : 0.0
            cav_r = _sim_discrete_net_sir(H_edge, h_rec, init_vec, K, Q_vec, D_vec; clamped_node = i)
            Hi = cav_r.H[i]
            cav_mat[r, i] = -expm1(-Hi)
            if was_inf == (Q_vec[i] <= Hi + 1e-12) || abs(Q_vec[i] - Hi) <= 1e-10
                matches += 1
            end
            total_checks += 1
        end
    end

    node_ind = vec(sum(ind_mat; dims = 1)) ./ n_replicates
    node_cav = vec(sum(cav_mat; dims = 1)) ./ n_replicates
    node_se_ind = n_replicates > 1 ?
        [sqrt(sum((ind_mat[r, i] - node_ind[i])^2 for r in 1:n_replicates) / (n_replicates * (n_replicates - 1))) for i in 1:N] :
        zeros(Float64, N)
    node_se_cav = n_replicates > 1 ?
        [sqrt(sum((cav_mat[r, i] - node_cav[i])^2 for r in 1:n_replicates) / (n_replicates * (n_replicates - 1))) for i in 1:N] :
        zeros(Float64, N)

    tot_ind = [sum(@view ind_mat[r, :]) for r in 1:n_replicates]
    tot_cav = [sum(@view cav_mat[r, :]) for r in 1:n_replicates]
    m_ind = sum(tot_ind) / n_replicates
    m_cav = sum(tot_cav) / n_replicates
    se_ind = n_replicates > 1 ?
        sqrt(sum((x - m_ind)^2 for x in tot_ind) / (n_replicates * (n_replicates - 1))) : 0.0
    se_cav = n_replicates > 1 ?
        sqrt(sum((x - m_cav)^2 for x in tot_cav) / (n_replicates * (n_replicates - 1))) : 0.0

    return CavityResult(node_ind, node_cav, node_se_ind, node_se_cav,
                        m_ind, m_cav, se_ind, se_cav, matches, total_checks)
end
