# ===========================================================================
# Lag-Aware Online RBPF & Online SMC² Surveillance (ADR-014 Extension)
# ===========================================================================
#
# Exact Bayesian filtering and joint parameter+state inference under delayed,
# out-of-order, and missing-at-random individual diagnostic test streams with
# real-time causal intervention feedback:
#
# 1. `LagAwareRBPF`:
#    Maintains a monotonically advancing committed anchor `OnlineRBPFSurveillance`
#    at finalized step `committed_step = k - max_delay`, plus an exact O(max_delay)
#    lookahead replay over `(committed_step + 1) : k` that:
#    - assimilates every test at its true collection step `s ∈ [k - max_delay, k]`,
#    - applies every node isolation strictly at its true execution step `t -> t + 1`
#      (never retroactively at collection step `s < t`), and
#    - delivers exact real-time step-`k` marginals, competing-source risk scores,
#      and unbiased marginal likelihood `log_evidence`.
#
# 2. `LagAwareSMC2`:
#    Maintains a monotonically advancing committed `OnlineSMC2Surveillance`
#    backbone at finalized step `committed_step = k - max_delay` (guaranteeing
#    zero ratio-of-estimators bias and exact PMMH rejuvenation over finalized
#    `(obs, isolations)` history), paired with an exact importance-weighted
#    real-time lookahead cloud over `(committed_step + 1) : k` using every
#    early-arrived test immediately without mutating the committed backbone.

# ---------------------------------------------------------------------------
# Internal helpers (placed above docstrings)
# ---------------------------------------------------------------------------

function _sp_isolate_smc2!(smc2::OnlineSMC2Surveillance,
                           nodes::AbstractVector{<:Integer})::OnlineSMC2Surveillance
    new_isos = _sp_dedup_new_isolations(smc2.isolated, nodes, smc2.N)
    isempty(new_isos) && return smc2
    push!(smc2.batch_history[smc2.step + 1], (IndividualTestObs[], copy(new_isos)))
    for i in new_isos
        smc2.isolated[i] = true
    end
    for j in 1:smc2.n_theta
        isolate_nodes!(smc2.inners[j], new_isos)
    end
    return smc2
end

function _sp_dedup_new_isolations(isolated::BitVector,
                                  nodes::AbstractVector{<:Integer},
                                  N::Int)::Vector{Int}
    out = Int[]
    seen = Set{Int}()
    for nd in nodes
        i = Int(nd)
        (1 <= i <= N) || throw(BoundsError(1:N, i))
        if !isolated[i] && !(i in seen)
            push!(seen, i)
            push!(out, i)
        end
    end
    return out
end

function _sp_compute_ess(w::Vector{Float64})::Float64
    M = length(w)
    sum_w2 = 0.0
    @inbounds for m in 1:M
        sum_w2 += w[m] * w[m]
    end
    return sum_w2 > 0.0 ? min(Float64(M), 1.0 / sum_w2) : 0.0
end

# ---------------------------------------------------------------------------
# 1. LagAwareRBPF
# ---------------------------------------------------------------------------

"""
    LagAwareRBPF(P, rec, founders; max_delay = 0, n_particles = 256,
                 ess_threshold = 0.5, prior = nothing)

Exact fixed-lag online Rao–Blackwellized Particle Filter for discrete-time
network SIR under delayed, stochastic-turnaround, or missing-at-random
individual diagnostic test streams (`IndividualTestObs(s, node, ...)` with
collection step `s ∈ [max(0, k - max_delay), k]`).

- Maintains a committed `OnlineRBPFSurveillance` backbone at finalized step
  `committed_step = k - max_delay` (never modified once finalized) and an exact
  `O(max_delay)` real-time lookahead filter `live_filt` at step `k`.
- Separates specimen **collection step** `o.step = s` from real-time
  **intervention execution step** `t`: isolating a node upon receiving a delayed
  positive result at step `k` only blocks transmission on `k -> k + 1` and
  later, never retroactively during `s -> k`.
- Reduces directly to zero-overhead `OnlineRBPFSurveillance` when `max_delay == 0`.
"""
mutable struct LagAwareRBPF
    N::Int
    P::Matrix{Float64}
    rec::Vector{Float64}
    founders::Vector{Int}
    prior::Union{Nothing, Matrix{Float64}}
    max_delay::Int
    n_particles::Int
    ess_threshold::Float64
    step::Int
    committed_step::Int
    committed_filt::OnlineRBPFSurveillance
    live_filt::OnlineRBPFSurveillance
    isolated::BitVector
    obs_by_step::Vector{Vector{IndividualTestObs}}   # 1-based index = step + 1
    new_iso_by_step::Vector{Vector{Int}}             # isolations applied at step -> step + 1
    last_ess::Float64
end

function LagAwareRBPF(P::AbstractMatrix{<:Real},
                      rec::AbstractVector{<:Real},
                      founders::AbstractVector{<:Integer};
                      max_delay::Integer = 0,
                      n_particles::Integer = 256,
                      ess_threshold::Real = 0.5,
                      prior = nothing)
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    fvec = Int.(collect(founders))
    for f in fvec; (1 <= f <= N) || throw(BoundsError(1:N, f)); end
    md = Int(max_delay)
    md >= 0 || throw(ArgumentError("max_delay must be >= 0; got $max_delay."))
    M = Int(n_particles)
    M >= 1 || throw(ArgumentError("n_particles must be >= 1; got $n_particles."))
    τ = Float64(ess_threshold)
    (isfinite(τ) && 0.0 <= τ <= 1.0) ||
        throw(ArgumentError("ess_threshold must lie in [0, 1]; got $ess_threshold."))

    prior_snap = if prior === nothing
        nothing
    else
        s0, a0, r0 = _sp_build_prior(N, fvec, prior)
        hcat(s0, a0, r0)
    end

    committed = OnlineRBPFSurveillance(Pf, rf, fvec;
                                       n_particles = M, ess_threshold = τ,
                                       prior = prior_snap)
    live = md == 0 ? committed : _sp_clone_online_filter(committed)
    init_commit = md == 0 ? 0 : -1
    return LagAwareRBPF(N, Pf, rf, fvec, prior_snap, md, M, τ,
                        0, init_commit, committed, live, falses(N),
                        [IndividualTestObs[]], [Int[]], Float64(M))
end

function Base.show(io::IO, filt::LagAwareRBPF)
    print(io, "LagAwareRBPF(N=", filt.N, ", M=", filt.n_particles,
          ", max_delay=", filt.max_delay, ", step=", filt.step,
          ", committed=", filt.committed_step, ", isolated=", count(filt.isolated),
          ", log_evidence=", round(filt.live_filt.log_evidence; digits = 4), ")")
end

function _lag_rbpf_advance_committed!(filt::LagAwareRBPF, target_commit::Int, rng::AbstractRNG)::Bool
    target_commit <= filt.committed_step && return false
    any_res = false
    for c in (filt.committed_step + 1):target_commit
        if c > 0
            step_predict!(filt.committed_filt, rng)
        end
        rc = assimilate_tests!(filt.committed_filt, filt.obs_by_step[c + 1], rng;
                               isolate_nodes = filt.new_iso_by_step[c + 1])
        any_res |= rc.resampled
        filt.committed_step = c
    end
    return any_res
end

function _lag_rbpf_rebuild_live!(filt::LagAwareRBPF, rng::AbstractRNG)::Bool
    if filt.committed_step == filt.step
        filt.live_filt = filt.committed_filt
        filt.last_ess = _sp_compute_ess(filt.live_filt.w)
        return false
    end
    lf = _sp_clone_online_filter(filt.committed_filt)
    last_ess = _sp_compute_ess(lf.w)
    any_res = false
    start_t = filt.committed_step + 1
    for t in start_t:filt.step
        if t > 0
            step_predict!(lf, rng)
        end
        iso_t = t < filt.step ? filt.new_iso_by_step[t + 1] : Int[]
        res_t = assimilate_tests!(lf, filt.obs_by_step[t + 1], rng; isolate_nodes = iso_t)
        any_res |= res_t.resampled
        last_ess = res_t.ess
        if res_t.collapsed
            lf.step = filt.step
            break
        end
    end
    # Ensure live_filt reflects all isolations active at the end of filt.step
    copyto!(lf.isolated, filt.isolated)
    filt.live_filt = lf
    filt.last_ess = lf.collapsed_at === nothing ? last_ess : 0.0
    return any_res
end

"""
    commit_finalized!(filt::LagAwareRBPF, rng::AbstractRNG = Random.default_rng()) -> NamedTuple

Explicitly close the current step's lag boundary and commit all finalized steps
up to `filt.step - filt.max_delay` into `filt.committed_filt`, then synchronize
`filt.live_filt`. Called automatically when advancing via `step_predict!`; call
explicitly after the final batch of step `k` (e.g., at horizon `K` or at the end
of a single-batch step loop) when no further observations with `o.step <= k - max_delay`
can arrive.
"""
function commit_finalized!(filt::LagAwareRBPF,
                           rng::AbstractRNG = Random.default_rng())
    target_commit = filt.step - filt.max_delay
    if target_commit <= filt.committed_step
        return (committed_step = filt.committed_step, resampled = false)
    end
    res_c = _lag_rbpf_advance_committed!(filt, target_commit, rng)
    res_l = filt.max_delay > 0 ? _lag_rbpf_rebuild_live!(filt, rng) : false
    return (committed_step = filt.committed_step, resampled = res_c || res_l)
end

"""
    isolate_nodes!(filt::LagAwareRBPF, nodes) -> LagAwareRBPF

Record permanent isolation of `nodes` taking effect at the current real-time
step `filt.step -> filt.step + 1` (never applied retroactively to earlier steps).
"""
function isolate_nodes!(filt::LagAwareRBPF,
                        nodes::AbstractVector{<:Integer})::LagAwareRBPF
    new_isos = _sp_dedup_new_isolations(filt.isolated, nodes, filt.N)
    isempty(new_isos) && return filt
    append!(filt.new_iso_by_step[filt.step + 1], new_isos)
    for i in new_isos
        filt.isolated[i] = true
    end
    isolate_nodes!(filt.live_filt, new_isos)
    if filt.committed_step == filt.step && filt.committed_filt !== filt.live_filt
        isolate_nodes!(filt.committed_filt, new_isos)
    end
    return filt
end

"""
    step_predict!(filt::LagAwareRBPF, rng::AbstractRNG = Random.default_rng()) -> LagAwareRBPF

Advance `LagAwareRBPF` from real-time step `k` to `k + 1`, committing any
newly finalized step `k - max_delay` into the backbone if needed and advancing
the live step-`k` filter under the current isolation mask.
"""
function step_predict!(filt::LagAwareRBPF,
                       rng::AbstractRNG = Random.default_rng())::LagAwareRBPF
    # Finalize any step whose max turnaround window has closed at end of filt.step
    target_commit = filt.step - filt.max_delay
    if target_commit > filt.committed_step
        _lag_rbpf_advance_committed!(filt, target_commit, rng)
        if filt.max_delay > 0
            _lag_rbpf_rebuild_live!(filt, rng)
        end
    end

    filt.step += 1
    push!(filt.obs_by_step, IndividualTestObs[])
    push!(filt.new_iso_by_step, Int[])
    if filt.max_delay == 0
        # Zero-delay fast path: live_filt === committed_filt
        step_predict!(filt.committed_filt, rng)
        filt.committed_step = filt.step
        filt.live_filt = filt.committed_filt
    else
        step_predict!(filt.live_filt, rng)
    end
    return filt
end

"""
    assimilate_tests!(filt::LagAwareRBPF,
                      observations::AbstractVector{IndividualTestObs},
                      rng::AbstractRNG = Random.default_rng();
                      isolate_nodes = Int[]) -> NamedTuple

Assimilate a batch of individual diagnostic test results released at current
real-time step `k = filt.step`. Each observation `o` carries its specimen
collection step `o.step` which must satisfy `max(0, k - max_delay) <= o.step <= k`
(and `o.step > committed_step` when `max_delay > 0`).

- Advances `committed_filt` monotonically up to finalized step `k - max_delay`.
- Rebuilds the `O(max_delay)` lookahead window whenever late observations
  (`o.step < k`) arrive or the committed anchor advances.
- Applies `isolate_nodes` strictly at step `k -> k + 1` (never retroactively).

Returns `(step_log_evidence, log_evidence, ess, resampled, collapsed, committed_step)`.
"""
function assimilate_tests!(filt::LagAwareRBPF,
                           observations::AbstractVector{IndividualTestObs},
                           rng::AbstractRNG = Random.default_rng();
                           isolate_nodes::AbstractVector{<:Integer} = Int[])
    k = filt.step
    min_step = max(0, k - filt.max_delay)
    # Validate all observations and isolation indices atomically before mutating state
    for o in observations
        (1 <= o.node <= filt.N) || throw(BoundsError(1:filt.N, o.node))
        if filt.max_delay == 0
            o.step == k ||
                throw(ArgumentError("Observation step $(o.step) does not match filter step $k (max_delay = 0)."))
        else
            (o.step >= min_step && o.step <= k && o.step > filt.committed_step) ||
                throw(ArgumentError("Observation collection step $(o.step) is outside active lag window [$(max(min_step, filt.committed_step + 1)), $k] for max_delay = $(filt.max_delay)."))
        end
    end
    new_isos = _sp_dedup_new_isolations(filt.isolated, isolate_nodes, filt.N)

    # Zero-delay fast path delegates directly to OnlineRBPFSurveillance
    if filt.max_delay == 0
        for o in observations
            push!(filt.obs_by_step[k + 1], o)
        end
        if !isempty(new_isos)
            append!(filt.new_iso_by_step[k + 1], new_isos)
            for i in new_isos; filt.isolated[i] = true; end
        end
        res = assimilate_tests!(filt.committed_filt, observations, rng; isolate_nodes = new_isos)
        filt.committed_step = k
        filt.live_filt = filt.committed_filt
        filt.last_ess = res.ess
        return (step_log_evidence = res.step_log_evidence,
                log_evidence = filt.live_filt.log_evidence,
                ess = res.ess,
                resampled = res.resampled,
                collapsed = res.collapsed,
                committed_step = filt.committed_step)
    end

    prev_le = filt.live_filt.log_evidence
    has_late = false
    for o in observations
        push!(filt.obs_by_step[o.step + 1], o)
        o.step < k && (has_late = true)
    end

    # Keep step k open during assimilate_tests! so multiple same-step calls
    # (including split max-lag batches at o.step == k - max_delay) remain valid;
    # finalized steps commit cleanly on step_predict! or explicit commit_finalized!.
    resampled = false
    if has_late
        resampled = _lag_rbpf_rebuild_live!(filt, rng)
        ess = filt.last_ess
    elseif !isempty(observations)
        # Only step-k (lag-0) tests arrived
        res_k = assimilate_tests!(filt.live_filt, observations, rng; isolate_nodes = Int[])
        ess = res_k.ess
        resampled = res_k.resampled
        filt.last_ess = ess
    else
        ess = filt.live_filt.collapsed_at === nothing ? _sp_compute_ess(filt.live_filt.w) : 0.0
        filt.last_ess = ess
    end

    if !isempty(new_isos)
        append!(filt.new_iso_by_step[k + 1], new_isos)
        for i in new_isos; filt.isolated[i] = true; end
        isolate_nodes!(filt.live_filt, new_isos)
    end

    collapsed = filt.live_filt.collapsed_at !== nothing
    cur_le = filt.live_filt.log_evidence
    step_le = collapsed ? (cur_le == -Inf ? -Inf : NaN) :
              (isfinite(prev_le) && isfinite(cur_le) ? cur_le - prev_le : cur_le)
    return (step_log_evidence = step_le,
            log_evidence = cur_le,
            ess = ess,
            resampled = resampled,
            collapsed = collapsed,
            committed_step = filt.committed_step)
end

posterior_marginals(filt::LagAwareRBPF) = posterior_marginals(filt.live_filt)

function node_risk_scores(filt::LagAwareRBPF;
                          sensitivity::Real = 0.9,
                          specificity::Real = 0.99,
                          target::Symbol = :I)
    return node_risk_scores(filt.live_filt;
                            sensitivity = sensitivity,
                            specificity = specificity,
                            target = target)
end

function select_next_tests(filt::LagAwareRBPF,
                           budget::Integer;
                           policy::Symbol = :max_info_gain,
                           sensitivity::Real = 0.9,
                           specificity::Real = 0.99,
                           target::Symbol = :I,
                           eligible = nothing,
                           exclude_isolated::Bool = true,
                           rng::AbstractRNG = Random.default_rng())::Vector{Int}
    return select_next_tests(filt.live_filt, budget;
                             policy = policy, sensitivity = sensitivity,
                             specificity = specificity, target = target,
                             eligible = eligible, exclude_isolated = exclude_isolated,
                             rng = rng)
end

# ---------------------------------------------------------------------------
# 2. LagAwareSMC2
# ---------------------------------------------------------------------------

"""
    LagAwareSMC2(A, founders; max_delay = 0, n_theta = 64, n_state = 32,
                 p_edge_prior = (1.0, 1.0), p_rec_prior = (1.0, 1.0),
                 fixed_rec = nothing, ess_theta_threshold = 0.5,
                 ess_state_threshold = 0.5, rejuvenate_steps = 1,
                 rejuvenate_proposal_sd = nothing, prior = nothing, seed = 1)

Exact fixed-lag Online SMC² for joint parameter (`p_edge`, `p_rec`) and
individual network SIR state filtering under delayed, stochastic-turnaround,
or missing-at-random diagnostic test streams.

**Exactness & Zero Ratio-of-Estimators Bias:**
- Advances the committed `OnlineSMC2Surveillance` backbone monotonically ONE
  finalized step at a time (`committed_step = k - max_delay`), applying exact
  Chopin–Jacob–Papaspiliopoulos incremental log-evidence updates and exact PMMH
  rejuvenation over finalized `(obs, isolations)` history.
- Builds a non-mutating real-time lookahead cloud `(live_inners, live_w)` over
  the open window `(committed_step + 1) : k`: each outer particle `j` clones
  its committed inner filter at `committed_step`, propagates forward under the
  exact historical real-time isolations, assimilates any early-arrived results
  at their true collection steps, and reweights by the unbiased incremental
  lookahead evidence `exp(Δℓ_j)` without ever mutating the committed backbone.
"""
mutable struct LagAwareSMC2
    N::Int
    A::Matrix{Float64}
    founders::Vector{Int}
    max_delay::Int
    n_theta::Int
    n_state::Int
    step::Int
    committed_step::Int
    committed_smc2::OnlineSMC2Surveillance
    live_inners::Vector{OnlineRBPFSurveillance}
    live_log_w::Vector{Float64}
    live_w::Vector{Float64}
    live_log_evidence::Float64
    live_collapsed_at::Union{Nothing, Int}
    isolated::BitVector
    obs_by_step::Vector{Vector{IndividualTestObs}}
    new_iso_by_step::Vector{Vector{Int}}
    last_ess_theta::Float64
end

function LagAwareSMC2(A::AbstractMatrix{<:Real},
                      founders::AbstractVector{<:Integer};
                      max_delay::Integer = 0,
                      n_theta::Integer = 64,
                      n_state::Integer = 32,
                      p_edge_prior::Tuple{Real, Real} = (1.0, 1.0),
                      p_rec_prior::Tuple{Real, Real} = (1.0, 1.0),
                      fixed_rec = nothing,
                      ess_theta_threshold::Real = 0.5,
                      ess_state_threshold::Real = 0.5,
                      rejuvenate_steps::Integer = 1,
                      rejuvenate_proposal_sd = nothing,
                      prior = nothing,
                      seed::Integer = 1)
    md = Int(max_delay)
    md >= 0 || throw(ArgumentError("max_delay must be >= 0; got $max_delay."))
    committed = OnlineSMC2Surveillance(A, founders;
                                       n_theta = n_theta, n_state = n_state,
                                       p_edge_prior = p_edge_prior,
                                       p_rec_prior = p_rec_prior,
                                       fixed_rec = fixed_rec,
                                       ess_theta_threshold = ess_theta_threshold,
                                       ess_state_threshold = ess_state_threshold,
                                       rejuvenate_steps = rejuvenate_steps,
                                       rejuvenate_proposal_sd = rejuvenate_proposal_sd,
                                       prior = prior, seed = seed)
    N = committed.N
    Nθ = committed.n_theta
    live_inners = md == 0 ? committed.inners :
                  OnlineRBPFSurveillance[_sp_clone_online_filter(committed.inners[j]) for j in 1:Nθ]
    init_commit = md == 0 ? 0 : -1
    return LagAwareSMC2(N, committed.A, committed.founders, md, Nθ, committed.n_state,
                        0, init_commit, committed, live_inners,
                        copy(committed.log_w), copy(committed.w),
                        0.0, nothing, falses(N),
                        [IndividualTestObs[]], [Int[]], Float64(Nθ))
end

function Base.show(io::IO, smc2::LagAwareSMC2)
    print(io, "LagAwareSMC2(N=", smc2.N, ", n_theta=", smc2.n_theta,
          ", n_state=", smc2.n_state, ", max_delay=", smc2.max_delay,
          ", step=", smc2.step, ", committed=", smc2.committed_step,
          ", log_evidence=", round(smc2.live_log_evidence; digits = 4), ")")
end

function _lag_smc2_advance_committed!(smc2::LagAwareSMC2, target_commit::Int, rng::AbstractRNG)
    target_commit <= smc2.committed_step && return (resampled = false, rejuvenated = false)
    any_res = false
    any_rej = false
    for c in (smc2.committed_step + 1):target_commit
        if c > 0
            step_predict!(smc2.committed_smc2, rng)
        end
        rc = assimilate_tests!(smc2.committed_smc2, smc2.obs_by_step[c + 1], rng;
                               isolate_nodes = smc2.new_iso_by_step[c + 1])
        any_res |= rc.resampled
        any_rej |= rc.rejuvenated
        smc2.committed_step = c
    end
    return (resampled = any_res, rejuvenated = any_rej)
end

"""
    commit_finalized!(smc2::LagAwareSMC2, rng::AbstractRNG = Random.default_rng()) -> NamedTuple

Explicitly close the current step's lag boundary and commit all finalized steps
up to `smc2.step - smc2.max_delay` into `smc2.committed_smc2` (running exact
incremental SMC² weight updates and PMMH rejuvenation as needed), then
synchronize the live lookahead cloud. Called automatically on `step_predict!`.
"""
function commit_finalized!(smc2::LagAwareSMC2,
                           rng::AbstractRNG = Random.default_rng())
    target_commit = smc2.step - smc2.max_delay
    if target_commit <= smc2.committed_step
        return (committed_step = smc2.committed_step, resampled = false, rejuvenated = false)
    end
    res_c = _lag_smc2_advance_committed!(smc2, target_commit, rng)
    if smc2.max_delay > 0
        _lag_smc2_rebuild_live!(smc2, rng)
    end
    return (committed_step = smc2.committed_step,
            resampled = res_c.resampled,
            rejuvenated = res_c.rejuvenated)
end

function _lag_smc2_rebuild_live!(smc2::LagAwareSMC2, rng::AbstractRNG)
    c_smc2 = smc2.committed_smc2
    Nθ = smc2.n_theta

    if smc2.committed_step == smc2.step
        smc2.live_inners = c_smc2.inners
        copyto!(smc2.live_log_w, c_smc2.log_w)
        copyto!(smc2.live_w, c_smc2.w)
        smc2.live_log_evidence = c_smc2.log_evidence
        smc2.live_collapsed_at = c_smc2.collapsed_at
        smc2.last_ess_theta = c_smc2.collapsed_at === nothing ? _sp_compute_ess(smc2.live_w) : 0.0
        return smc2
    end

    if c_smc2.collapsed_at !== nothing
        smc2.live_collapsed_at = c_smc2.collapsed_at
        smc2.live_log_evidence = -Inf
        fill!(smc2.live_log_w, -Inf)
        fill!(smc2.live_w, 0.0)
        smc2.last_ess_theta = 0.0
        return smc2
    end

    new_inners = Vector{OnlineRBPFSurveillance}(undef, Nθ)
    new_log_w = Vector{Float64}(undef, Nθ)
    start_t = smc2.committed_step + 1
    for j in 1:Nθ
        base_lw = c_smc2.log_w[j]
        inner_j = _sp_clone_online_filter(c_smc2.inners[j])
        if !isfinite(base_lw)
            # Keep step/isolation counters synchronized even for zero-weight outer particles
            inner_j.step = smc2.step
            copyto!(inner_j.isolated, smc2.isolated)
            new_inners[j] = inner_j
            new_log_w[j] = -Inf
            continue
        end
        dl_j = 0.0
        for t in start_t:smc2.step
            if t > 0
                step_predict!(inner_j, rng)
            end
            iso_t = t < smc2.step ? smc2.new_iso_by_step[t + 1] : Int[]
            rt = assimilate_tests!(inner_j, smc2.obs_by_step[t + 1], rng; isolate_nodes = iso_t)
            if rt.collapsed || !isfinite(rt.step_log_evidence)
                dl_j = -Inf
                inner_j.step = smc2.step
                break
            end
            dl_j += rt.step_log_evidence
        end
        copyto!(inner_j.isolated, smc2.isolated)
        new_inners[j] = inner_j
        new_log_w[j] = isfinite(dl_j) ? (base_lw + dl_j) : -Inf
    end

    smc2.live_inners = new_inners
    lse = _sp_logsumexp(new_log_w)
    if !isfinite(lse)
        smc2.live_collapsed_at = smc2.step
        smc2.live_log_evidence = -Inf
        fill!(smc2.live_log_w, -Inf)
        fill!(smc2.live_w, 0.0)
        smc2.last_ess_theta = 0.0
        return smc2
    end
    smc2.live_collapsed_at = nothing
    smc2.live_log_evidence = c_smc2.log_evidence + lse
    @inbounds for j in 1:Nθ
        smc2.live_log_w[j] = new_log_w[j] - lse
        smc2.live_w[j] = exp(smc2.live_log_w[j])
    end
    smc2.last_ess_theta = _sp_compute_ess(smc2.live_w)
    return smc2
end

"""
    isolate_nodes!(smc2::OnlineSMC2Surveillance, nodes) -> OnlineSMC2Surveillance

Mark `nodes` as isolated in `smc2` (and all inner state filters), recording the
isolation into `batch_history[smc2.step + 1]` for faithful PMMH rejuvenation replay.
"""
isolate_nodes!(smc2::OnlineSMC2Surveillance, nodes::AbstractVector{<:Integer}) =
    _sp_isolate_smc2!(smc2, nodes)

"""
    isolate_nodes!(smc2::LagAwareSMC2, nodes) -> LagAwareSMC2

Record permanent isolation of `nodes` taking effect at `smc2.step -> smc2.step + 1`
(never applied retroactively to earlier steps).
"""
function isolate_nodes!(smc2::LagAwareSMC2,
                        nodes::AbstractVector{<:Integer})::LagAwareSMC2
    new_isos = _sp_dedup_new_isolations(smc2.isolated, nodes, smc2.N)
    isempty(new_isos) && return smc2
    append!(smc2.new_iso_by_step[smc2.step + 1], new_isos)
    for i in new_isos
        smc2.isolated[i] = true
    end
    if smc2.committed_step == smc2.step
        _sp_isolate_smc2!(smc2.committed_smc2, new_isos)
    else
        for j in 1:smc2.n_theta
            isolate_nodes!(smc2.live_inners[j], new_isos)
        end
    end
    return smc2
end

"""
    step_predict!(smc2::LagAwareSMC2, rng::AbstractRNG = Random.default_rng()) -> LagAwareSMC2

Advance `LagAwareSMC2` from real-time step `k` to `k + 1`.
"""
function step_predict!(smc2::LagAwareSMC2,
                       rng::AbstractRNG = Random.default_rng())::LagAwareSMC2
    target_commit = smc2.step - smc2.max_delay
    if target_commit > smc2.committed_step
        _lag_smc2_advance_committed!(smc2, target_commit, rng)
        if smc2.max_delay > 0
            _lag_smc2_rebuild_live!(smc2, rng)
        end
    end

    smc2.step += 1
    push!(smc2.obs_by_step, IndividualTestObs[])
    push!(smc2.new_iso_by_step, Int[])
    if smc2.max_delay == 0
        step_predict!(smc2.committed_smc2, rng)
        smc2.committed_step = smc2.step
        smc2.live_inners = smc2.committed_smc2.inners
    else
        if smc2.live_collapsed_at !== nothing
            for j in 1:smc2.n_theta
                smc2.live_inners[j].step = smc2.step
            end
        else
            for j in 1:smc2.n_theta
                step_predict!(smc2.live_inners[j], rng)
            end
        end
    end
    return smc2
end

"""
    assimilate_tests!(smc2::LagAwareSMC2,
                      observations::AbstractVector{IndividualTestObs},
                      rng::AbstractRNG = Random.default_rng();
                      isolate_nodes = Int[]) -> NamedTuple

Assimilate a batch of individual diagnostic test results released at real-time
step `k = smc2.step` into `LagAwareSMC2`, advancing the committed SMC² backbone
monotonically to `k - max_delay` and updating the live step-`k` importance-weighted
posterior cloud.

Returns `(step_log_evidence, log_evidence, ess_theta, resampled, rejuvenated,
collapsed, committed_step)`.
"""
function assimilate_tests!(smc2::LagAwareSMC2,
                           observations::AbstractVector{IndividualTestObs},
                           rng::AbstractRNG = Random.default_rng();
                           isolate_nodes::AbstractVector{<:Integer} = Int[])
    k = smc2.step
    min_step = max(0, k - smc2.max_delay)
    for o in observations
        (1 <= o.node <= smc2.N) || throw(BoundsError(1:smc2.N, o.node))
        if smc2.max_delay == 0
            o.step == k ||
                throw(ArgumentError("Observation step $(o.step) does not match SMC² step $k (max_delay = 0)."))
        else
            (o.step >= min_step && o.step <= k && o.step > smc2.committed_step) ||
                throw(ArgumentError("Observation collection step $(o.step) is outside active lag window [$(max(min_step, smc2.committed_step + 1)), $k] for max_delay = $(smc2.max_delay)."))
        end
    end
    new_isos = _sp_dedup_new_isolations(smc2.isolated, isolate_nodes, smc2.N)

    # Zero-delay fast path delegates directly to OnlineSMC2Surveillance
    if smc2.max_delay == 0
        for o in observations
            push!(smc2.obs_by_step[k + 1], o)
        end
        if !isempty(new_isos)
            append!(smc2.new_iso_by_step[k + 1], new_isos)
            for i in new_isos; smc2.isolated[i] = true; end
        end
        res = assimilate_tests!(smc2.committed_smc2, observations, rng; isolate_nodes = new_isos)
        smc2.committed_step = k
        smc2.live_inners = smc2.committed_smc2.inners
        copyto!(smc2.live_log_w, smc2.committed_smc2.log_w)
        copyto!(smc2.live_w, smc2.committed_smc2.w)
        smc2.live_log_evidence = smc2.committed_smc2.log_evidence
        smc2.live_collapsed_at = smc2.committed_smc2.collapsed_at
        smc2.last_ess_theta = res.ess_theta
        return (step_log_evidence = res.step_log_evidence,
                log_evidence = smc2.live_log_evidence,
                ess_theta = res.ess_theta,
                resampled = res.resampled,
                rejuvenated = res.rejuvenated,
                collapsed = res.collapsed,
                committed_step = smc2.committed_step)
    end

    prev_le = smc2.live_log_evidence
    has_late = false
    for o in observations
        push!(smc2.obs_by_step[o.step + 1], o)
        o.step < k && (has_late = true)
    end

    # Keep step k open during assimilate_tests! so multiple same-step calls
    # (including split max-lag batches at o.step == k - max_delay) remain valid;
    # finalized steps commit cleanly on step_predict! or explicit commit_finalized!.
    if has_late
        _lag_smc2_rebuild_live!(smc2, rng)
    elseif !isempty(observations)
        # Only step-k (lag-0) tests arrived
        if smc2.live_collapsed_at === nothing
            Nθ = smc2.n_theta
            for j in 1:Nθ
                isfinite(smc2.live_log_w[j]) || continue
                rj = assimilate_tests!(smc2.live_inners[j], observations, rng; isolate_nodes = Int[])
                if rj.collapsed || !isfinite(rj.step_log_evidence)
                    smc2.live_log_w[j] = -Inf
                else
                    smc2.live_log_w[j] += rj.step_log_evidence
                end
            end
            lse = _sp_logsumexp(smc2.live_log_w)
            if !isfinite(lse)
                smc2.live_collapsed_at = k
                smc2.live_log_evidence = -Inf
                fill!(smc2.live_log_w, -Inf)
                fill!(smc2.live_w, 0.0)
                smc2.last_ess_theta = 0.0
            else
                smc2.live_log_evidence += lse
                @inbounds for j in 1:Nθ
                    smc2.live_log_w[j] -= lse
                    smc2.live_w[j] = exp(smc2.live_log_w[j])
                end
                smc2.last_ess_theta = _sp_compute_ess(smc2.live_w)
            end
        end
    else
        smc2.last_ess_theta = smc2.live_collapsed_at === nothing ? _sp_compute_ess(smc2.live_w) : 0.0
    end

    if !isempty(new_isos)
        append!(smc2.new_iso_by_step[k + 1], new_isos)
        for i in new_isos; smc2.isolated[i] = true; end
        for j in 1:smc2.n_theta
            isolate_nodes!(smc2.live_inners[j], new_isos)
        end
    end

    collapsed = smc2.live_collapsed_at !== nothing
    cur_le = smc2.live_log_evidence
    step_le = collapsed ? (cur_le == -Inf ? -Inf : NaN) :
              (isfinite(prev_le) && isfinite(cur_le) ? cur_le - prev_le : cur_le)
    return (step_log_evidence = step_le,
            log_evidence = cur_le,
            ess_theta = smc2.last_ess_theta,
            resampled = false,
            rejuvenated = false,
            collapsed = collapsed,
            committed_step = smc2.committed_step)
end

function smc2_parameter_posterior(smc2::LagAwareSMC2)
    thetas = smc2.committed_smc2.thetas
    d = size(thetas, 1)
    Nθ = smc2.n_theta
    pnames = d == 1 ? [:p_edge] : [:p_edge, :p_rec]
    if smc2.live_collapsed_at !== nothing
        return (param_names = pnames, mean = fill(NaN, d), sd = fill(NaN, d),
                ess_theta = 0.0, particles = fill(NaN, Nθ, d), weights = zeros(Float64, Nθ))
    end
    pts = Matrix{Float64}(undef, Nθ, d)
    @inbounds for j in 1:Nθ, k in 1:d
        pts[j, k] = _sp_sigmoid(thetas[k, j])
    end
    w = smc2.live_w
    μ = Float64[sum(w[j] * pts[j, k] for j in 1:Nθ) for k in 1:d]
    sd = Float64[sqrt(max(0.0, sum(w[j] * (pts[j, k] - μ[k])^2 for j in 1:Nθ))) for k in 1:d]
    ess = _sp_compute_ess(w)
    return (param_names = pnames, mean = μ, sd = sd, ess_theta = ess,
            particles = pts, weights = copy(w))
end

function posterior_marginals(smc2::LagAwareSMC2)
    N = smc2.N
    if smc2.live_collapsed_at !== nothing
        return (S = fill(NaN, N), I = fill(NaN, N), R = fill(NaN, N))
    end
    S = zeros(Float64, N); I = zeros(Float64, N); R = zeros(Float64, N)
    for j in 1:smc2.n_theta
        wj = smc2.live_w[j]
        wj == 0.0 && continue
        mj = posterior_marginals(smc2.live_inners[j])
        @inbounds for i in 1:N
            S[i] += wj * mj.S[i]
            I[i] += wj * mj.I[i]
            R[i] += wj * mj.R[i]
        end
    end
    @inbounds for i in 1:N
        sn, an, rn = _sp_normalize_triple(S[i], I[i], R[i])
        S[i] = sn; I[i] = an; R[i] = rn
    end
    return (S = S, I = I, R = R)
end

function node_risk_scores(smc2::LagAwareSMC2;
                          sensitivity::Real = 0.9,
                          specificity::Real = 0.99,
                          target::Symbol = :I)
    se = Float64(sensitivity); sp = Float64(specificity)
    (isfinite(se) && 0.0 <= se <= 1.0 && isfinite(sp) && 0.0 <= sp <= 1.0) ||
        throw(ArgumentError("sensitivity and specificity must lie in [0, 1]."))
    qS, qI, qR = _sp_test_pos_probs(se, sp, target)
    hS = _sp_binary_entropy(qS)
    hI = _sp_binary_entropy(qI)
    hR = _sp_binary_entropy(qR)

    N = smc2.N
    if smc2.live_collapsed_at !== nothing
        nanv = fill(NaN, N)
        return (S = copy(nanv), I = copy(nanv), R = copy(nanv),
                entropy = copy(nanv), info_gain = copy(nanv),
                param_info_gain = copy(nanv), downstream_risk = copy(nanv))
    end

    thetas = smc2.committed_smc2.thetas
    d_th = size(thetas, 1)
    S = zeros(Float64, N); I = zeros(Float64, N); R = zeros(Float64, N)
    dr = zeros(Float64, N)

    grp_id = Dict{Vector{Float64}, Int}()
    grp_w  = Float64[]
    grp_wq = Vector{Vector{Float64}}()

    for j in 1:smc2.n_theta
        wj = smc2.live_w[j]
        wj == 0.0 && continue
        scj = node_risk_scores(smc2.live_inners[j];
                               sensitivity = se, specificity = sp, target = target)
        key = Float64[thetas[k, j] for k in 1:d_th]
        gid = get(grp_id, key, 0)
        if gid == 0
            gid = length(grp_w) + 1
            grp_id[key] = gid
            push!(grp_w, 0.0)
            push!(grp_wq, zeros(Float64, N))
        end
        grp_w[gid] += wj
        gwq = grp_wq[gid]
        @inbounds for i in 1:N
            S[i] += wj * scj.S[i]
            I[i] += wj * scj.I[i]
            R[i] += wj * scj.R[i]
            dr[i] += wj * scj.downstream_risk[i]
            qj = scj.S[i] * qS + scj.I[i] * qI + scj.R[i] * qR
            gwq[i] += wj * qj
        end
    end

    qbar_total = zeros(Float64, N)
    eh_theta = zeros(Float64, N)
    for g in eachindex(grp_w)
        wg = grp_w[g]
        wg <= 0.0 && continue
        inv_wg = 1.0 / wg
        gwq = grp_wq[g]
        @inbounds for i in 1:N
            qg = gwq[i] * inv_wg
            qbar_total[i] += wg * qg
            eh_theta[i] += wg * _sp_binary_entropy(qg)
        end
    end

    ent = Vector{Float64}(undef, N)
    mi  = Vector{Float64}(undef, N)
    pmi = Vector{Float64}(undef, N)
    uninformative = abs((se + sp) - 1.0) <= 1e-15
    @inbounds for i in 1:N
        sn, an, rn = _sp_normalize_triple(S[i], I[i], R[i])
        S[i] = sn; I[i] = an; R[i] = rn
        ent[i] = _sp_triple_entropy(sn, an, rn)
        if uninformative
            mi[i] = 0.0
            pmi[i] = 0.0
        else
            qb = sn * qS + an * qI + rn * qR
            h_qb = _sp_binary_entropy(qb)
            ig = h_qb - (sn * hS + an * hI + rn * hR)
            mi[i] = ig > 0.0 ? ig : 0.0
            pig = _sp_binary_entropy(qbar_total[i]) - eh_theta[i]
            pmi[i] = pig <= 0.0 ? 0.0 : (pig > mi[i] ? mi[i] : pig)
        end
    end

    return (S = S, I = I, R = R, entropy = ent, info_gain = mi,
            param_info_gain = pmi, downstream_risk = dr)
end

function select_next_tests(smc2::LagAwareSMC2,
                           budget::Integer;
                           policy::Symbol = :max_param_info_gain,
                           sensitivity::Real = 0.9,
                           specificity::Real = 0.99,
                           target::Symbol = :I,
                           eligible = nothing,
                           exclude_isolated::Bool = true,
                           rng::AbstractRNG = Random.default_rng())::Vector{Int}
    B = Int(budget)
    B >= 0 || throw(ArgumentError("budget must be >= 0; got $budget."))
    (policy === :max_prob_I || policy === :max_entropy ||
     policy === :max_info_gain || policy === :max_param_info_gain ||
     policy === :max_downstream_risk || policy === :random) ||
        throw(ArgumentError("Unsupported SMC² policy :$policy."))
    se = Float64(sensitivity); sp = Float64(specificity)
    (isfinite(se) && 0.0 <= se <= 1.0 && isfinite(sp) && 0.0 <= sp <= 1.0) ||
        throw(ArgumentError("sensitivity and specificity must lie in [0, 1]."))
    _sp_test_pos_probs(se, sp, target)

    cand = if eligible === nothing
        Int[i for i in 1:smc2.N if !(exclude_isolated && smc2.isolated[i])]
    else
        c = unique(Int.(collect(eligible)))
        for i in c; (1 <= i <= smc2.N) || throw(BoundsError(1:smc2.N, i)); end
        exclude_isolated ? Int[i for i in c if !smc2.isolated[i]] : c
    end
    (B == 0 || isempty(cand)) && return Int[]
    k_pick = min(B, length(cand))

    if policy === :random || smc2.live_collapsed_at !== nothing
        perm = randperm(rng, length(cand))
        return Int[cand[perm[i]] for i in 1:k_pick]
    end

    scores = node_risk_scores(smc2; sensitivity = se, specificity = sp, target = target)
    metric = if policy === :max_prob_I
        scores.I
    elseif policy === :max_entropy
        scores.entropy
    elseif policy === :max_info_gain
        scores.info_gain
    elseif policy === :max_param_info_gain
        scores.param_info_gain
    else
        scores.downstream_risk
    end
    order = sortperm(cand; by = i -> (metric[i], scores.downstream_risk[i], -i), rev = true)
    return Int[cand[order[j]] for j in 1:k_pick]
end
