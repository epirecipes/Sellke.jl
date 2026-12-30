# ===========================================================================
# ADR-013 Follow-Ups:
#   1. Exact Pseudo-Marginal Metropolis–Hastings (`rbpf_pmmh`, `rbpf_pmmh_sir`)
#   2. Online Adaptive Targeted Testing & Risk-Guided Surveillance
#      (`OnlineRBPFSurveillance`, `select_next_tests`, `simulate_adaptive_testing`)
# ===========================================================================

# ---------------------------------------------------------------------------
# Internal helpers (placed above docstrings)
# ---------------------------------------------------------------------------

@inline function _sp_sigmoid(η::Float64)::Float64
    if η >= 0.0
        return 1.0 / (1.0 + exp(-η))
    else
        e = exp(η)
        return e / (1.0 + e)
    end
end

@inline function _sp_logit(p::Float64)::Float64
    return log(p / (1.0 - p))
end

@inline function _sp_log_sigmoid(η::Float64)::Float64
    return η >= 0.0 ? -log1p(exp(-η)) : (η - log1p(exp(η)))
end

@inline function _sp_log_one_minus_sigmoid(η::Float64)::Float64
    return η >= 0.0 ? (-η - log1p(exp(-η))) : -log1p(exp(η))
end

# Exact log-density of η = logit(p) when p ~ Beta(α, β):
# log π_η(η) = α * log σ(η) + β * log(1 - σ(η)) - log B(α, β)
@inline function _sp_logit_beta_logpdf(η::Float64, α::Float64, β::Float64)::Float64
    return α * _sp_log_sigmoid(η) + β * _sp_log_one_minus_sigmoid(η) -
           logbeta(α, β)
end

@inline function _sp_binary_entropy(p::Float64)::Float64
    (p <= 0.0 || p >= 1.0) && return 0.0
    return -(p * log(p) + (1.0 - p) * log1p(-p))
end

@inline function _sp_triple_entropy(s::Float64, a::Float64, r::Float64)::Float64
    h = 0.0
    (0.0 < s < 1.0) && (h -= s * log(s))
    (0.0 < a < 1.0) && (h -= a * log(a))
    (0.0 < r < 1.0) && (h -= r * log(r))
    return h > 0.0 ? h : 0.0
end

@inline function _sp_test_pos_probs(sensitivity::Float64, specificity::Float64, target::Symbol)
    q_tgt = sensitivity
    q_non = 1.0 - specificity
    if target === :I
        return (q_non, q_tgt, q_non)
    elseif target === :R
        return (q_non, q_non, q_tgt)
    elseif target === :IR
        return (q_non, q_tgt, q_tgt)
    else
        throw(ArgumentError("target must be :I, :R, or :IR; got :$target."))
    end
end

function _sp_unpack_model_tuple(m)
    if m isa Tuple && length(m) == 2
        return (m[1], m[2], nothing)
    elseif m isa Tuple && length(m) == 3
        return (m[1], m[2], m[3])
    else
        throw(ArgumentError("param_to_model(theta) must return (P, rec) or (P, rec, prior)."))
    end
end

function _sp_eval_pf_for_pmmh(P, rec, founders, K, observations, prior,
                              filter_method::Symbol, n_particles::Int,
                              ess_threshold::Float64, pf_seed::Integer)
    if filter_method === :rbpf
        return rbpf_filter(P, rec, founders, K, observations;
                           n_particles = n_particles, ess_threshold = ess_threshold,
                           seed = pf_seed, prior = prior)
    elseif filter_method === :bootstrap
        return bootstrap_sir_filter(P, rec, founders, K, observations;
                                    n_particles = n_particles, ess_threshold = ess_threshold,
                                    seed = pf_seed, prior = prior)
    else
        throw(ArgumentError("filter_method must be :rbpf or :bootstrap; got :$filter_method."))
    end
end

# ---------------------------------------------------------------------------
# Follow-Up 1: Exact Pseudo-Marginal Metropolis–Hastings (`rbpf_pmmh`)
# ---------------------------------------------------------------------------

"""
    RBPFPMMHResult

Output of `rbpf_pmmh` or `rbpf_pmmh_sir` (Andrieu & Roberts 2009 exact
pseudo-marginal Metropolis–Hastings targeting `p(θ | y_{0:K})`):
- `samples::Matrix{Float64}`: `(n_iter - burnin) × d` post-burnin parameter draws
- `all_samples::Matrix{Float64}`: `n_iter × d` full chain including burnin
- `log_liks::Vector{Float64}`: retained particle `log_evidence` at each iteration
- `log_priors::Vector{Float64}`: `log_prior` at each iteration (on sampling space)
- `accepted::BitVector`: acceptance indicator per iteration
- `accept_rate::Float64`: post-burnin acceptance rate
- `n_iter::Int`, `burnin::Int`
- `param_names::Vector{Symbol}`
- `posterior_mean::Vector{Float64}`, `posterior_sd::Vector{Float64}`
- `method::Symbol`: `:rbpf` or `:bootstrap`
- `min_ess::Float64`: minimum particle-filter ESS across post-burnin retained states (particle ESS, distinct from MCMC ESS)
"""
struct RBPFPMMHResult
    samples::Matrix{Float64}
    all_samples::Matrix{Float64}
    log_liks::Vector{Float64}
    log_priors::Vector{Float64}
    accepted::BitVector
    accept_rate::Float64
    n_iter::Int
    burnin::Int
    param_names::Vector{Symbol}
    posterior_mean::Vector{Float64}
    posterior_sd::Vector{Float64}
    method::Symbol
    min_ess::Float64
end

function Base.show(io::IO, res::RBPFPMMHResult)
    print(io, "RBPFPMMHResult(method=:", res.method, ", kept=", size(res.samples, 1),
          ", accept_rate=", round(res.accept_rate; digits = 3),
          ", mean=", round.(res.posterior_mean; digits = 4), ")")
end

"""
    rbpf_pmmh(param_to_model, log_prior, theta0, founders, K, observations;
              proposal_sd = 0.2, n_iter = 500, burnin = 100, n_particles = 64,
              ess_threshold = 0.5, filter_method = :rbpf,
              transform = identity, param_names = nothing,
              init_retries = 20, seed = 1) -> RBPFPMMHResult

Exact Pseudo-Marginal Metropolis–Hastings (Andrieu & Roberts 2009) using the
unbiased marginal likelihood estimator `exp(log_evidence)` from `rbpf_filter`
(or `bootstrap_sir_filter` when `filter_method = :bootstrap`).

- `param_to_model(θ)` returns `(P, rec)` or `(P, rec, prior)` for sampling-space
  vector `θ::Vector{Float64}` (must be deterministic and non-mutating).
- `log_prior(θ)` returns the log prior density in the sampling space (including
  any change-of-variables Jacobian; must be deterministic and non-mutating);
  proposals with `log_prior(θ) == -Inf` are rejected before running the particle filter.
- `transform(θ)` maps sampling-space draws to reported parameter coordinates
  stored in `samples` and `all_samples` (default `identity`; must return a
  fixed-length finite vector).
"""
function rbpf_pmmh(param_to_model,
                   log_prior,
                   theta0::AbstractVector{<:Real},
                   founders::AbstractVector{<:Integer},
                   K::Integer,
                   observations::AbstractVector{IndividualTestObs};
                   proposal_sd = 0.2,
                   n_iter::Integer = 500,
                   burnin::Integer = 100,
                   n_particles::Integer = 64,
                   ess_threshold::Real = 0.5,
                   filter_method::Symbol = :rbpf,
                   transform = identity,
                   param_names = nothing,
                   init_retries::Integer = 20,
                   seed::Integer = 1)::RBPFPMMHResult
    θ_cur = Float64.(collect(theta0))
    d = length(θ_cur)
    d >= 1 || throw(ArgumentError("theta0 must be non-empty."))
    all(isfinite, θ_cur) || throw(ArgumentError("theta0 must be finite."))
    ni = Int(n_iter)
    bi = Int(burnin)
    (ni >= 2 && 0 <= bi < ni) ||
        throw(ArgumentError("Require n_iter >= 2 and 0 <= burnin < n_iter; got n_iter=$n_iter, burnin=$burnin."))
    M = Int(n_particles)
    M >= 1 || throw(ArgumentError("n_particles must be >= 1; got $n_particles."))
    τ = Float64(ess_threshold)
    (isfinite(τ) && 0.0 <= τ <= 1.0) ||
        throw(ArgumentError("ess_threshold must lie in [0, 1]; got $ess_threshold."))
    (filter_method === :rbpf || filter_method === :bootstrap) ||
        throw(ArgumentError("filter_method must be :rbpf or :bootstrap; got :$filter_method."))
    ir = Int(init_retries)
    ir >= 1 || throw(ArgumentError("init_retries must be >= 1; got $init_retries."))

    prop_sd = if proposal_sd isa Real
        s = Float64(proposal_sd)
        (isfinite(s) && s > 0.0) || throw(ArgumentError("proposal_sd must be finite and > 0."))
        fill(s, d)
    else
        sv = Float64.(collect(proposal_sd))
        (length(sv) == d && all(x -> isfinite(x) && x > 0.0, sv)) ||
            throw(ArgumentError("proposal_sd vector must have length $d with all entries > 0."))
        sv
    end

    rep0 = Float64.(collect(transform(copy(θ_cur))))
    d_out = length(rep0)
    (d_out >= 1 && all(isfinite, rep0)) ||
        throw(ArgumentError("transform(theta0) must return a non-empty finite vector."))

    pnames = if param_names === nothing
        Symbol[Symbol("θ", i) for i in 1:d_out]
    else
        pv = Symbol[Symbol(x) for x in param_names]
        length(pv) == d_out ||
            throw(ArgumentError("param_names length $(length(pv)) != transformed dimension d_out = $d_out."))
        pv
    end

    lp_cur = Float64(log_prior(copy(θ_cur)))
    isfinite(lp_cur) || throw(ArgumentError("Initial theta0 has non-finite log_prior = $lp_cur."))

    rng = MersenneTwister(Int(seed))
    P0, rec0, pr0 = _sp_unpack_model_tuple(param_to_model(copy(θ_cur)))
    ll_cur = -Inf
    ess_cur = Inf
    for _ in 1:ir
        pf_seed = rand(rng, UInt64)
        res0 = _sp_eval_pf_for_pmmh(P0, rec0, founders, K, observations, pr0,
                                    filter_method, M, τ, pf_seed)
        if isfinite(res0.log_evidence)
            ll_cur = res0.log_evidence
            ess_cur = minimum(res0.ess)
            break
        end
    end
    isfinite(ll_cur) ||
        throw(ArgumentError("Initial theta0 produced -Inf log_evidence across $ir attempts; increase n_particles or verify observations have positive likelihood."))

    all_samples = Matrix{Float64}(undef, ni, d_out)
    log_liks = Vector{Float64}(undef, ni)
    log_priors = Vector{Float64}(undef, ni)
    accepted = falses(ni)
    min_ess = Inf
    rep_cur = copy(rep0)

    θ_prop = similar(θ_cur)
    for it in 1:ni
        @inbounds for j in 1:d
            θ_prop[j] = θ_cur[j] + prop_sd[j] * randn(rng)
        end
        lp_prop = Float64(log_prior(copy(θ_prop)))
        acc = false
        if isfinite(lp_prop)
            P_p, rec_p, pr_p = _sp_unpack_model_tuple(param_to_model(copy(θ_prop)))
            pf_seed = rand(rng, UInt64)
            res_p = _sp_eval_pf_for_pmmh(P_p, rec_p, founders, K, observations, pr_p,
                                         filter_method, M, τ, pf_seed)
            ll_prop = res_p.log_evidence
            if isfinite(ll_prop)
                log_alpha = (lp_prop + ll_prop) - (lp_cur + ll_cur)
                if log_alpha >= 0.0 || log(rand(rng)) < log_alpha
                    rep_prop = Float64.(collect(transform(copy(θ_prop))))
                    (length(rep_prop) == d_out && all(isfinite, rep_prop)) ||
                        throw(ArgumentError("transform(θ) must return a finite vector of constant length $d_out; got length $(length(rep_prop))."))
                    copyto!(θ_cur, θ_prop)
                    copyto!(rep_cur, rep_prop)
                    lp_cur = lp_prop
                    ll_cur = ll_prop
                    ess_cur = minimum(res_p.ess)
                    acc = true
                end
            end
        end
        @inbounds for j in 1:d_out
            all_samples[it, j] = rep_cur[j]
        end
        log_liks[it] = ll_cur
        log_priors[it] = lp_cur
        accepted[it] = acc
        if it > bi
            min_ess = min(min_ess, ess_cur)
        end
    end

    kept = all_samples[(bi + 1):ni, :]
    n_kept = ni - bi
    acc_rate = count(@view accepted[(bi + 1):ni]) / n_kept
    pmean = Float64[sum(@view kept[:, j]) / n_kept for j in 1:d_out]
    psd = if n_kept > 1
        Float64[sqrt(sum((kept[r, j] - pmean[j])^2 for r in 1:n_kept) / (n_kept - 1)) for j in 1:d_out]
    else
        fill(NaN, d_out)
    end

    return RBPFPMMHResult(kept, all_samples, log_liks, log_priors, accepted,
                          acc_rate, ni, bi, pnames, pmean, psd,
                          filter_method, min_ess)
end

"""
    rbpf_pmmh_sir(A, founders, K, observations;
                  p_edge_prior = (1.0, 1.0), p_rec_prior = (1.0, 1.0),
                  fixed_rec = nothing,
                  init_p_edge = 0.3, init_p_rec = 0.3,
                  proposal_sd = 0.35, n_iter = 500, burnin = 100,
                  n_particles = 64, ess_threshold = 0.5,
                  filter_method = :rbpf, prior = nothing, seed = 1) -> RBPFPMMHResult

Convenience exact PMMH sampler for discrete network SIR on contact weight
matrix `A` (entries in `[0, 1]`, zero diagonal), with edge transmission
probabilities `P[i, j] = p_edge * A[i, j]` and homogeneous recovery probability
`rec[j] = p_rec` (or fixed vector/scalar `fixed_rec`).

Samples unconstrained logit coordinates with exact Beta-prior Jacobians
`log π_η(η) = α log σ(η) + β log(1 - σ(η)) - log B(α, β)` and returns
posterior draws on the natural probability scale `(p_edge, p_rec)` (or
`(p_edge,)` when `fixed_rec !== nothing`).
"""
function rbpf_pmmh_sir(A::AbstractMatrix{<:Real},
                       founders::AbstractVector{<:Integer},
                       K::Integer,
                       observations::AbstractVector{IndividualTestObs};
                       p_edge_prior::Tuple{Real, Real} = (1.0, 1.0),
                       p_rec_prior::Tuple{Real, Real} = (1.0, 1.0),
                       fixed_rec = nothing,
                       init_p_edge::Real = 0.3,
                       init_p_rec::Real = 0.3,
                       proposal_sd = 0.35,
                       n_iter::Integer = 500,
                       burnin::Integer = 100,
                       n_particles::Integer = 64,
                       ess_threshold::Real = 0.5,
                       filter_method::Symbol = :rbpf,
                       prior = nothing,
                       init_retries::Integer = 20,
                       seed::Integer = 1)::RBPFPMMHResult
    Af = _sp_validate_prob_matrix(A)
    N = size(Af, 1)
    αe, βe = Float64(p_edge_prior[1]), Float64(p_edge_prior[2])
    (isfinite(αe) && isfinite(βe) && αe > 0.0 && βe > 0.0) ||
        throw(ArgumentError("p_edge_prior Beta(α, β) requires α > 0, β > 0."))
    pe0 = Float64(init_p_edge)
    (isfinite(pe0) && 0.0 < pe0 < 1.0) ||
        throw(ArgumentError("init_p_edge must lie strictly in (0, 1); got $init_p_edge."))

    if fixed_rec !== nothing
        rec_fixed = fixed_rec isa Real ?
            _sp_validate_rec_probs(fill(Float64(fixed_rec), N), N) :
            _sp_validate_rec_probs(fixed_rec, N)
        p2m = function (η::Vector{Float64})
            pe = _sp_sigmoid(η[1])
            return (pe .* Af, rec_fixed, prior)
        end
        lp = η -> _sp_logit_beta_logpdf(η[1], αe, βe)
        tr = η -> Float64[_sp_sigmoid(η[1])]
        return rbpf_pmmh(p2m, lp, Float64[_sp_logit(pe0)], founders, K, observations;
                         proposal_sd = proposal_sd, n_iter = n_iter, burnin = burnin,
                         n_particles = n_particles, ess_threshold = ess_threshold,
                         filter_method = filter_method, transform = tr,
                         param_names = [:p_edge], init_retries = init_retries, seed = seed)
    end

    αr, βr = Float64(p_rec_prior[1]), Float64(p_rec_prior[2])
    (isfinite(αr) && isfinite(βr) && αr > 0.0 && βr > 0.0) ||
        throw(ArgumentError("p_rec_prior Beta(α, β) requires α > 0, β > 0."))
    pr0 = Float64(init_p_rec)
    (isfinite(pr0) && 0.0 < pr0 < 1.0) ||
        throw(ArgumentError("init_p_rec must lie strictly in (0, 1); got $init_p_rec."))

    p2m = function (η::Vector{Float64})
        pe = _sp_sigmoid(η[1])
        pr = _sp_sigmoid(η[2])
        return (pe .* Af, fill(pr, N), prior)
    end
    lp = η -> _sp_logit_beta_logpdf(η[1], αe, βe) + _sp_logit_beta_logpdf(η[2], αr, βr)
    tr = η -> Float64[_sp_sigmoid(η[1]), _sp_sigmoid(η[2])]
    return rbpf_pmmh(p2m, lp, Float64[_sp_logit(pe0), _sp_logit(pr0)], founders, K, observations;
                     proposal_sd = proposal_sd, n_iter = n_iter, burnin = burnin,
                     n_particles = n_particles, ess_threshold = ess_threshold,
                     filter_method = filter_method, transform = tr,
                     param_names = [:p_edge, :p_rec], init_retries = init_retries, seed = seed)
end

# ---------------------------------------------------------------------------
# Follow-Up 2: Online Adaptive Targeted Testing & Risk-Guided Surveillance
# ---------------------------------------------------------------------------

"""
    OnlineRBPFSurveillance(P, rec, founders; n_particles = 256,
                           ess_threshold = 0.5, prior = nothing)

Stateful online Rao–Blackwellized Particle Filter for real-time
individual-level surveillance, risk scoring, adaptive test targeting, and
closed-loop test-and-isolate control on a discrete-time SIR contact network.
Each particle maintains an exact conditional product law updated via exact
`O(1)` per-node Bayes rules; the finite-particle normalized posterior is a
self-normalized Monte Carlo approximation.
"""
mutable struct OnlineRBPFSurveillance
    N::Int
    P::Matrix{Float64}
    rec::Vector{Float64}
    out_nbrs::Vector{Vector{Int}}
    out_vals::Vector{Vector{Float64}}
    in_nbrs::Vector{Vector{Int}}
    in_vals::Vector{Vector{Float64}}
    particles::Vector{ForwardSIR}
    _scratch::Vector{ForwardSIR}
    log_w::Vector{Float64}
    w::Vector{Float64}
    isolated::BitVector
    step::Int
    ess_threshold::Float64
    log_evidence::Float64
    collapsed_at::Union{Nothing, Int}
end

function OnlineRBPFSurveillance(P::AbstractMatrix{<:Real},
                                rec::AbstractVector{<:Real},
                                founders::AbstractVector{<:Integer};
                                n_particles::Integer = 256,
                                ess_threshold::Real = 0.5,
                                prior = nothing)
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    M = Int(n_particles)
    M >= 1 || throw(ArgumentError("n_particles must be >= 1; got $n_particles."))
    τ = Float64(ess_threshold)
    (isfinite(τ) && 0.0 <= τ <= 1.0) ||
        throw(ArgumentError("ess_threshold must lie in [0, 1]; got $ess_threshold."))

    base = ForwardSIR(Pf, rf, founders; prior = prior)
    adj = _sp_sparse_adj(Pf)
    particles = [copy(base) for _ in 1:M]
    scratch = [copy(base) for _ in 1:M]
    log_w = fill(-log(Float64(M)), M)
    w = fill(1.0 / M, M)
    return OnlineRBPFSurveillance(N, Pf, rf, base.out_nbrs, base.out_vals,
                                  adj.in_nbrs, adj.in_vals,
                                  particles, scratch, log_w, w,
                                  falses(N), 0, τ, 0.0, nothing)
end

function Base.show(io::IO, filt::OnlineRBPFSurveillance)
    print(io, "OnlineRBPFSurveillance(N=", filt.N, ", M=", length(filt.particles),
          ", step=", filt.step, ", isolated=", count(filt.isolated),
          ", log_evidence=", round(filt.log_evidence; digits = 4), ")")
end

"""
    isolate_nodes!(filt::OnlineRBPFSurveillance, nodes) -> OnlineRBPFSurveillance

Mark `nodes` as isolated in `filt` so they neither transmit nor receive new
infections on subsequent `step_predict!` calls (normal recovery continues).
Validates all indices before mutating `filt.isolated`.
"""
function isolate_nodes!(filt::OnlineRBPFSurveillance,
                        nodes::AbstractVector{<:Integer})::OnlineRBPFSurveillance
    idxs = Int[Int(nd) for nd in nodes]
    for i in idxs
        (1 <= i <= filt.N) || throw(BoundsError(1:filt.N, i))
    end
    for i in idxs
        filt.isolated[i] = true
    end
    return filt
end

"""
    step_predict!(filt::OnlineRBPFSurveillance, rng::AbstractRNG = Random.default_rng()) -> OnlineRBPFSurveillance

Advance all `ForwardSIR` particles in `filt` by one discrete step under the
current `filt.isolated` mask.
"""
function step_predict!(filt::OnlineRBPFSurveillance,
                       rng::AbstractRNG = Random.default_rng())::OnlineRBPFSurveillance
    filt.step += 1
    filt.collapsed_at !== nothing && return filt
    iso = any(filt.isolated) ? filt.isolated : nothing
    for m in eachindex(filt.particles)
        advance_state!(filt.particles[m], rng; isolated = iso)
    end
    return filt
end

"""
    assimilate_tests!(filt::OnlineRBPFSurveillance,
                      observations::AbstractVector{IndividualTestObs},
                      rng::AbstractRNG = Random.default_rng();
                      isolate_nodes = Int[]) -> NamedTuple

Assimilate individual diagnostic test observations at `filt.step` via exact
`O(1)` per-observation Bayes updates inside each particle, update particle
weights and `filt.log_evidence`, apply zero-weight-proof systematic resampling
when `ESS < ess_threshold * M`, and optionally isolate `isolate_nodes` for
subsequent transitions.

Returns `(step_log_evidence, ess, resampled, collapsed)`.
"""
function assimilate_tests!(filt::OnlineRBPFSurveillance,
                           observations::AbstractVector{IndividualTestObs},
                           rng::AbstractRNG = Random.default_rng();
                           isolate_nodes::AbstractVector{<:Integer} = Int[])
    # Validate all observations and isolation indices upfront before mutating state
    for o in observations
        (1 <= o.node <= filt.N) || throw(BoundsError(1:filt.N, o.node))
        o.step == filt.step ||
            throw(ArgumentError("Observation step $(o.step) does not match filter step $(filt.step)."))
    end
    iso_idxs = Int[Int(nd) for nd in isolate_nodes]
    for i in iso_idxs
        (1 <= i <= filt.N) || throw(BoundsError(1:filt.N, i))
    end

    if filt.collapsed_at !== nothing
        for i in iso_idxs; filt.isolated[i] = true; end
        return (step_log_evidence = NaN, ess = 0.0, resampled = false, collapsed = true)
    end

    M = length(filt.particles)
    step_le = 0.0
    if !isempty(observations)
        @inbounds for m in 1:M
            isfinite(filt.log_w[m]) || continue
            pm = filt.particles[m]
            dl = 0.0
            for o in observations
                nd = o.node
                ls, li, lr = o.likelihood
                ns = pm.s[nd] * ls
                na = pm.a[nd] * li
                nr = pm.r[nd] * lr
                Z = ns + na + nr
                if Z <= 0.0
                    dl = -Inf
                    break
                end
                dl += log(Z)
                invZ = 1.0 / Z
                pm.s[nd] = ns * invZ
                pm.a[nd] = na * invZ
                pm.r[nd] = nr * invZ
            end
            filt.log_w[m] += dl
        end

        lse = _sp_logsumexp(filt.log_w)
        if !isfinite(lse)
            filt.collapsed_at = filt.step
            filt.log_evidence = -Inf
            fill!(filt.w, 0.0)
            for i in iso_idxs; filt.isolated[i] = true; end
            return (step_log_evidence = -Inf, ess = 0.0, resampled = false, collapsed = true)
        end
        step_le = lse
        filt.log_evidence += lse
        @inbounds for m in 1:M
            filt.log_w[m] -= lse
            filt.w[m] = exp(filt.log_w[m])
        end
    end

    sum_w2 = 0.0
    @inbounds for m in 1:M
        sum_w2 += filt.w[m] * filt.w[m]
    end
    ess = sum_w2 > 0.0 ? min(Float64(M), 1.0 / sum_w2) : 0.0

    resampled = false
    if ess < filt.ess_threshold * M - 1e-12 * M && ess > 0.0
        anc = _sp_systematic_resample(filt.w, rng)
        for m in 1:M
            _sp_copy_state!(filt._scratch[m], filt.particles[anc[m]])
        end
        filt.particles, filt._scratch = filt._scratch, filt.particles
        fill!(filt.log_w, -log(Float64(M)))
        fill!(filt.w, 1.0 / M)
        resampled = true
    end

    for i in iso_idxs; filt.isolated[i] = true; end
    return (step_log_evidence = step_le, ess = ess, resampled = resampled, collapsed = false)
end

"""
    posterior_marginals(filt::OnlineRBPFSurveillance) -> NamedTuple

Return current particle-weighted posterior node marginals `(S, I, R)` (each a
length-`N` vector, normalized onto the probability simplex; `NaN` if the filter
has collapsed).
"""
function posterior_marginals(filt::OnlineRBPFSurveillance)
    N = filt.N
    if filt.collapsed_at !== nothing
        return (S = fill(NaN, N), I = fill(NaN, N), R = fill(NaN, N))
    end
    S = zeros(Float64, N)
    I = zeros(Float64, N)
    R = zeros(Float64, N)
    @inbounds for m in eachindex(filt.particles)
        wm = filt.w[m]
        wm == 0.0 && continue
        pm = filt.particles[m]
        for i in 1:N
            S[i] += wm * pm.s[i]
            I[i] += wm * pm.a[i]
            R[i] += wm * pm.r[i]
        end
    end
    @inbounds for i in 1:N
        sn, an, rn = _sp_normalize_triple(S[i], I[i], R[i])
        S[i] = sn; I[i] = an; R[i] = rn
    end
    return (S = S, I = I, R = R)
end

"""
    node_risk_scores(filt::OnlineRBPFSurveillance; sensitivity = 0.9,
                     specificity = 0.99, target = :I) -> NamedTuple

Compute per-node surveillance acquisition metrics from the current RBPF
posterior:
- `S, I, R`: filtered posterior state probabilities
- `entropy`: Shannon state entropy `H(π_i) = -∑_x π_i(x) log π_i(x)` (nats)
- `info_gain`: exact 1-step binary-test mutual information
  `I(X_i; Y_i | y_{0:t}) = h_2(q̄_i) - ∑_x π_i(x) h_2(q_x)` (nats)
- `downstream_risk`: exact particle-posterior expected immediate onward
  infections prevented by isolating node `i`, accounting for both posterior
  joint dependence and competing infection sources:
  `∑_m W_m a_i^{(m)} ∑_{u ∉ D, u ≠ i} P[u, i] s_u^{(m)} ∏_{j ∉ D, j ≠ i} (1 - P[u, j] a_j^{(m)})`
  (0 if node `i` is already isolated)
"""
function node_risk_scores(filt::OnlineRBPFSurveillance;
                          sensitivity::Real = 0.9,
                          specificity::Real = 0.99,
                          target::Symbol = :I)
    se = Float64(sensitivity)
    sp = Float64(specificity)
    (isfinite(se) && 0.0 <= se <= 1.0 && isfinite(sp) && 0.0 <= sp <= 1.0) ||
        throw(ArgumentError("sensitivity and specificity must lie in [0, 1]."))
    qS, qI, qR = _sp_test_pos_probs(se, sp, target)
    hS = _sp_binary_entropy(qS)
    hI = _sp_binary_entropy(qI)
    hR = _sp_binary_entropy(qR)

    marg = posterior_marginals(filt)
    N = filt.N
    if filt.collapsed_at !== nothing
        return (S = marg.S, I = marg.I, R = marg.R,
                entropy = fill(NaN, N), info_gain = fill(NaN, N),
                downstream_risk = fill(NaN, N))
    end

    ent = Vector{Float64}(undef, N)
    mi  = Vector{Float64}(undef, N)
    dr  = zeros(Float64, N)
    uninformative = abs((se + sp) - 1.0) <= 1e-15
    @inbounds for i in 1:N
        si = marg.S[i]; ai = marg.I[i]; ri = marg.R[i]
        ent[i] = _sp_triple_entropy(si, ai, ri)
        if uninformative
            mi[i] = 0.0
        else
            qbar = si * qS + ai * qI + ri * qR
            ig = _sp_binary_entropy(qbar) - (si * hS + ai * hI + ri * hR)
            mi[i] = ig > 0.0 ? ig : 0.0
        end
    end

    # Exact particle-wise expected immediate onward infections prevented by isolating i:
    # D_i = ∑_m W_m a_i^(m) ∑_{u∉D, u≠i} P[u, i] s_u^(m) ∏_{j∉D, j≠i} (1 - P[u, j] a_j^(m))
    # Computed in O(M(N + |E|)) via prefix/suffix products over unisolated incoming edges of u.
    iso = filt.isolated
    max_in_deg = maximum(length, filt.in_nbrs; init = 0)
    pref = Vector{Float64}(undef, max_in_deg)
    suf  = Vector{Float64}(undef, max_in_deg)
    act_src = Vector{Int}(undef, max_in_deg)
    act_p   = Vector{Float64}(undef, max_in_deg)
    act_a   = Vector{Float64}(undef, max_in_deg)

    @inbounds for m in eachindex(filt.particles)
        wm = filt.w[m]
        wm == 0.0 && continue
        pm = filt.particles[m]
        for u in 1:N
            iso[u] && continue
            su = pm.s[u]
            su <= 0.0 && continue
            nbrs = filt.in_nbrs[u]
            vals = filt.in_vals[u]
            d = 0
            for k in eachindex(nbrs)
                j = nbrs[k]
                iso[j] && continue
                aj = pm.a[j]
                aj <= 0.0 && continue
                d += 1
                act_src[d] = j
                act_p[d] = vals[k]
                act_a[d] = aj
            end
            d == 0 && continue
            acc = 1.0
            for k in 1:d
                pref[k] = acc
                acc *= (1.0 - act_p[k] * act_a[k])
            end
            acc = 1.0
            for k in d:-1:1
                suf[k] = acc
                acc *= (1.0 - act_p[k] * act_a[k])
            end
            w_su = wm * su
            for k in 1:d
                dr[act_src[k]] += w_su * act_p[k] * act_a[k] * (pref[k] * suf[k])
            end
        end
    end

    return (S = marg.S, I = marg.I, R = marg.R,
            entropy = ent, info_gain = mi, downstream_risk = dr)
end

"""
    select_next_tests(filt::OnlineRBPFSurveillance, budget::Integer;
                      policy = :max_info_gain, sensitivity = 0.9,
                      specificity = 0.99, target = :I,
                      eligible = nothing, exclude_isolated = true,
                      rng = Random.default_rng()) -> Vector{Int}

Select up to `budget` distinct nodes to test next based solely on the current
RBPF posterior `filt`:
- `:max_prob_I`: highest posterior infection probability `I_i`
- `:max_entropy`: highest Shannon state entropy `H(π_i)`
- `:max_info_gain`: highest exact binary-test mutual information `I(X_i; Y_i)`
- `:max_downstream_risk`: highest expected immediate prevented onward infections
- `:random`: uniform random subset of eligible nodes
"""
function select_next_tests(filt::OnlineRBPFSurveillance,
                           budget::Integer;
                           policy::Symbol = :max_info_gain,
                           sensitivity::Real = 0.9,
                           specificity::Real = 0.99,
                           target::Symbol = :I,
                           eligible = nothing,
                           exclude_isolated::Bool = true,
                           rng::AbstractRNG = Random.default_rng())::Vector{Int}
    B = Int(budget)
    B >= 0 || throw(ArgumentError("budget must be >= 0; got $budget."))
    (policy === :max_prob_I || policy === :max_entropy ||
     policy === :max_info_gain || policy === :max_downstream_risk ||
     policy === :random) ||
        throw(ArgumentError("policy must be :max_prob_I, :max_entropy, :max_info_gain, :max_downstream_risk, or :random; got :$policy."))
    se = Float64(sensitivity)
    sp = Float64(specificity)
    (isfinite(se) && 0.0 <= se <= 1.0 && isfinite(sp) && 0.0 <= sp <= 1.0) ||
        throw(ArgumentError("sensitivity and specificity must lie in [0, 1]."))
    _sp_test_pos_probs(se, sp, target)

    cand = if eligible === nothing
        Int[i for i in 1:filt.N if !(exclude_isolated && filt.isolated[i])]
    else
        c = unique(Int.(collect(eligible)))
        for i in c
            (1 <= i <= filt.N) || throw(BoundsError(1:filt.N, i))
        end
        exclude_isolated ? Int[i for i in c if !filt.isolated[i]] : c
    end

    (B == 0 || isempty(cand)) && return Int[]
    k_pick = min(B, length(cand))

    if policy === :random || filt.collapsed_at !== nothing
        perm = randperm(rng, length(cand))
        return Int[cand[perm[i]] for i in 1:k_pick]
    end

    scores = node_risk_scores(filt; sensitivity = sensitivity,
                              specificity = specificity, target = target)
    metric = if policy === :max_prob_I
        scores.I
    elseif policy === :max_entropy
        scores.entropy
    elseif policy === :max_info_gain
        scores.info_gain
    else
        scores.downstream_risk
    end

    # Break ties deterministically via downstream_risk, then node index
    order = sortperm(cand; by = i -> (metric[i], scores.downstream_risk[i], -i), rev = true)
    return Int[cand[order[j]] for j in 1:k_pick]
end

"""
    AdaptiveTestingResult

Summary of a closed-loop adaptive testing (and optional isolation) simulation
produced by `simulate_adaptive_testing`.
"""
struct AdaptiveTestingResult
    policy::Symbol
    K::Int
    budget::Int
    isolate_positive::Bool
    total_tests::Int
    true_positives::Int
    false_positives::Int
    false_negatives::Int
    final_ever_infected::Int
    secondary_cases::Int
    isolated_count::Int
    mean_brier_I::Float64
    min_ess::Float64
    log_evidence::Float64
    collapsed_at::Union{Nothing, Int}
    tested_by_step::Vector{Vector{Int}}
end

function Base.show(io::IO, res::AdaptiveTestingResult)
    print(io, "AdaptiveTestingResult(policy=:", res.policy,
          ", TP=", res.true_positives, "/", res.total_tests,
          ", secondary=", res.secondary_cases,
          ", brier_I=", round(res.mean_brier_I; digits = 4), ")")
end

"""
    simulate_adaptive_testing(P, rec, founders, K;
                              budget = 3, policy = :max_info_gain,
                              sensitivity = 0.9, specificity = 0.99,
                              target = :I, isolate_positive = false,
                              test_steps = 1:K, n_particles = 128,
                              ess_threshold = 0.5, prior = nothing,
                              truth_seed = 1, filter_seed = 101,
                              policy_seed = 201) -> AdaptiveTestingResult

Simulate a ground-truth discrete network SIR outbreak coupled with an online
`OnlineRBPFSurveillance` controller that selects `budget` nodes at each step in
`test_steps` using ONLY the filtered posterior (zero peeking at ground truth).

When `isolate_positive = true`, every node that tests positive at step `k` is
isolated in BOTH the ground-truth dynamics and the online RBPF filter for all
subsequent steps `k' > k` (an exact `F_k`-adapted intervention).
"""
function simulate_adaptive_testing(P::AbstractMatrix{<:Real},
                                   rec::AbstractVector{<:Real},
                                   founders::AbstractVector{<:Integer},
                                   K::Integer;
                                   budget::Integer = 3,
                                   policy::Symbol = :max_info_gain,
                                   sensitivity::Real = 0.9,
                                   specificity::Real = 0.99,
                                   target::Symbol = :I,
                                   isolate_positive::Bool = false,
                                   test_steps = nothing,
                                   n_particles::Integer = 128,
                                   ess_threshold::Real = 0.5,
                                   prior = nothing,
                                   truth_seed::Integer = 1,
                                   filter_seed::Integer = 101,
                                   policy_seed::Integer = 201)::AdaptiveTestingResult
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    B = Int(budget)
    B >= 0 || throw(ArgumentError("budget must be >= 0; got $budget."))
    (policy === :max_prob_I || policy === :max_entropy ||
     policy === :max_info_gain || policy === :max_downstream_risk ||
     policy === :random) ||
        throw(ArgumentError("policy must be :max_prob_I, :max_entropy, :max_info_gain, :max_downstream_risk, or :random; got :$policy."))
    se = Float64(sensitivity)
    sp = Float64(specificity)
    (isfinite(se) && 0.0 <= se <= 1.0 && isfinite(sp) && 0.0 <= sp <= 1.0) ||
        throw(ArgumentError("sensitivity and specificity must lie in [0, 1]."))
    qS, qI, qR = _sp_test_pos_probs(se, sp, target)
    s0, a0, _ = _sp_build_prior(N, founders, prior)
    adj = _sp_sparse_adj(Pf)

    tsteps = test_steps === nothing ? Set{Int}(1:Ki) : Set{Int}(Int.(collect(test_steps)))
    for s in tsteps
        (0 <= s <= Ki) || throw(ArgumentError("test_steps entry $s out of 0:$Ki."))
    end

    # Domain-separated RNG streams prevent hidden truth-filter correlation even if
    # callers pass identical numeric seeds for truth_seed, filter_seed, and policy_seed.
    rng_truth = MersenneTwister(hash((:sellke_sp_truth, Int(truth_seed))))
    rng_filt  = MersenneTwister(hash((:sellke_sp_filter, Int(filter_seed))))
    rng_pol   = MersenneTwister(hash((:sellke_sp_policy, Int(policy_seed))))

    # Initialize ground truth from prior / founders
    x_true = Vector{Int8}(undef, N)
    xn = Vector{Int8}(undef, N)
    @inbounds for i in 1:N
        u = rand(rng_truth)
        x_true[i] = u < s0[i] ? Int8(0) : (u < s0[i] + a0[i] ? Int8(1) : Int8(2))
    end
    init_ever_inf = count(x -> x != 0, x_true)
    true_iso = falses(N)

    filt = OnlineRBPFSurveillance(Pf, rf, founders;
                                  n_particles = n_particles,
                                  ess_threshold = ess_threshold,
                                  prior = prior)

    total_tests = 0
    tp = 0; fp = 0; fn = 0
    brier_sum = 0.0
    brier_n = 0
    min_ess = Float64(n_particles)
    tested_by_step = [Int[] for _ in 0:Ki]

    for k in 0:Ki
        if k > 0
            # Advance ground truth under true_iso
            @inbounds for i in 1:N
                xi = x_true[i]
                if xi == 0
                    if true_iso[i]
                        xn[i] = Int8(0)
                    else
                        lsurv = 0.0
                        nbrs = adj.in_nbrs[i]
                        vals = adj.in_vals[i]
                        for m in eachindex(nbrs)
                            src = nbrs[m]
                            if !true_iso[src] && x_true[src] == 1
                                lsurv += _sp_log1m(vals[m])
                            end
                        end
                        p_inf = _sp_one_minus_exp(lsurv)
                        xn[i] = (p_inf > 0.0 && rand(rng_truth) < p_inf) ? Int8(1) : Int8(0)
                    end
                elseif xi == 1
                    xn[i] = (rf[i] > 0.0 && rand(rng_truth) < rf[i]) ? Int8(2) : Int8(1)
                else
                    xn[i] = Int8(2)
                end
            end
            copyto!(x_true, xn)
            step_predict!(filt, rng_filt)
        end

        if k in tsteps && B > 0
            chosen = select_next_tests(filt, B;
                                       policy = policy, sensitivity = se,
                                       specificity = sp, target = target,
                                       exclude_isolated = isolate_positive,
                                       rng = rng_pol)
            tested_by_step[k + 1] = chosen
            obs_k = IndividualTestObs[]
            pos_nodes = Int[]
            for nd in chosen
                xi = x_true[nd]
                p_pos = xi == 0 ? qS : (xi == 1 ? qI : qR)
                is_pos = rand(rng_truth) < p_pos
                is_tgt = (target === :I && xi == 1) ||
                         (target === :R && xi == 2) ||
                         (target === :IR && xi != 0)
                total_tests += 1
                if is_pos && is_tgt
                    tp += 1
                elseif is_pos && !is_tgt
                    fp += 1
                elseif !is_pos && is_tgt
                    fn += 1
                end
                push!(obs_k, IndividualTestObs(k, nd, is_pos;
                                               sensitivity = se, specificity = sp,
                                               target = target))
                if isolate_positive && is_pos
                    push!(pos_nodes, nd)
                end
            end
            res_a = assimilate_tests!(filt, obs_k, rng_filt; isolate_nodes = pos_nodes)
            min_ess = min(min_ess, res_a.ess)
            if isolate_positive
                for nd in pos_nodes
                    true_iso[nd] = true
                end
            end
        end

        marg = posterior_marginals(filt)
        if filt.collapsed_at === nothing
            @inbounds for i in 1:N
                y_i = x_true[i] == 1 ? 1.0 : 0.0
                brier_sum += (marg.I[i] - y_i)^2
                brier_n += 1
            end
        end
    end

    final_ever = count(x -> x != 0, x_true)
    mean_brier = (filt.collapsed_at === nothing && brier_n > 0) ? (brier_sum / brier_n) : NaN
    return AdaptiveTestingResult(policy, Ki, B, isolate_positive,
                                 total_tests, tp, fp, fn,
                                 final_ever, final_ever - init_ever_inf,
                                 count(true_iso), mean_brier, min_ess,
                                 filt.log_evidence, filt.collapsed_at,
                                 tested_by_step)
end
