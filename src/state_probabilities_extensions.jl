# ===========================================================================
# ADR-013 Inference Extensions:
#   1. Multi-Stage Erlang ForwardSEIR & RBPF (`ForwardSEIR`, `rbpf_seir_filter`,
#      `exact_discrete_seir_hmm_filter`)
#   2. Correlated / Block-Correlated PMMH (`correlated_rbpf_pmmh`,
#      `correlated_rbpf_pmmh_sir` — Deligiannidis, Doucet & Pitt 2018)
#   3. Online SMC² Joint Parameter+State Filtering & Active Parameter-Learning
#      Surveillance (`OnlineSMC2Surveillance`, `smc2_parameter_posterior`,
#      `param_info_gain` BALD acquisition — Chopin, Jacob & Papaspiliopoulos 2013)
# ===========================================================================

# ---------------------------------------------------------------------------
# Internal helpers (placed above docstrings)
# ---------------------------------------------------------------------------

@inline function _sp_rand_log_gamma(rng::AbstractRNG, α::Float64)::Float64
    if α >= 1.0
        g = rand(rng, Gamma(α, 1.0))
        while g <= 0.0
            g = rand(rng, Gamma(α, 1.0))
        end
        return log(g)
    end
    # Exact scaling identity: G_α =_d G_{α+1} * U^(1/α), avoiding underflow for small α
    g1 = rand(rng, Gamma(α + 1.0, 1.0))
    while g1 <= 0.0
        g1 = rand(rng, Gamma(α + 1.0, 1.0))
    end
    u = rand(rng)
    while u <= 0.0
        u = rand(rng)
    end
    return log(g1) + log(u) / α
end

@inline function _sp_rand_logit_beta(rng::AbstractRNG, α::Float64, β::Float64)::Float64
    return _sp_rand_log_gamma(rng, α) - _sp_rand_log_gamma(rng, β)
end

@inline function _sp_normcdf(z::Float64)::Float64
    u = 0.5 * erfc(-z * 0.7071067811865475)
    # Clamp strictly into [0, 1) to stay compatible with uniform [0, 1) draws
    return u >= 1.0 ? prevfloat(1.0) : (u < 0.0 ? 0.0 : u)
end

function _sp_checked_pow(base::Int, exp_n::Int, max_states::Int, fname::String)::Int
    max_states >= 1 || throw(ArgumentError("$fname requires max_states >= 1; got $max_states."))
    n_states = 1
    for _ in 1:exp_n
        n_states > max_states ÷ base && throw(ArgumentError(
            "$fname requires $(base)^$exp_n > max_states = $max_states."))
        n_states *= base
    end
    return n_states
end

function _sp_normalize_simplex!(v::AbstractVector{Float64})
    tot = 0.0
    @inbounds for i in eachindex(v)
        vi = v[i] > 0.0 ? v[i] : 0.0
        v[i] = vi
        tot += vi
    end
    if tot > 0.0
        invt = 1.0 / tot
        @inbounds for i in eachindex(v)
            v[i] *= invt
        end
    else
        fill!(v, 0.0)
        v[end] = 1.0
    end
    return v
end

function _sp_build_seir_prior(N::Int, n_E::Int, n_I::Int, founders, prior)
    K_st = 2 + n_E + n_I
    pi0 = zeros(Float64, K_st, N)
    if prior !== nothing
        size(prior) == (N, K_st) ||
            throw(ArgumentError("prior must have size ($N, $K_st) = (N, 2 + n_E + n_I); got $(size(prior))."))
        @inbounds for i in 1:N
            tot = 0.0
            for s in 1:K_st
                v = Float64(prior[i, s])
                (isfinite(v) && v >= 0.0) ||
                    throw(ArgumentError("prior[$i, $s] = $v must be finite and >= 0."))
                pi0[s, i] = v
                tot += v
            end
            abs(tot - 1.0) <= 1e-9 ||
                throw(ArgumentError("prior row $i sums to $tot; expected 1.0."))
            invt = 1.0 / tot
            for s in 1:K_st
                pi0[s, i] *= invt
            end
        end
        return pi0
    end
    # Default: founders start in I_1 (state index 2 + n_E), all others in S (index 1)
    i1_idx = 2 + n_E
    @inbounds for i in 1:N
        pi0[1, i] = 1.0
    end
    for f in founders
        fi = Int(f)
        (1 <= fi <= N) || throw(BoundsError(1:N, fi))
        pi0[1, fi] = 0.0
        pi0[i1_idx, fi] = 1.0
    end
    return pi0
end

# Exact rejection-free non-empty subset offer sampler consuming pre-allocated
# uniform draws from `u_edges` indexed by directed edge IDs `eids`.
@inline function _sp_sample_nonempty_offers_u!(hit::BitVector,
                                               nbrs::Vector{Int},
                                               probs::Vector{Float64},
                                               suf_log_q::Vector{Float64},
                                               eids::Vector{Int},
                                               u_edges::AbstractVector{Float64})
    any_hit = false
    d = length(nbrs)
    @inbounds for k in 1:d
        pk = probs[k]
        uk = u_edges[eids[k]]
        if any_hit
            if uk < pk
                hit[nbrs[k]] = true
            end
        else
            if k == d
                hit[nbrs[k]] = true
                any_hit = true
            else
                denom = _sp_one_minus_exp(_sp_log1m(pk) + suf_log_q[k])
                p_cond = denom > 0.0 ? min(1.0, pk / denom) : 1.0
                if uk < p_cond
                    hit[nbrs[k]] = true
                    any_hit = true
                end
            end
        end
    end
    return nothing
end

# Sorted systematic resampling using a supplied uniform offset u0 ∈ [0, 1).
# Any deterministic permutation of particles preserves exact unbiasedness
# E[N_m | w] = M * w_m while inducing strong positive correlation between
# coupled particle clouds in Deligiannidis–Doucet–Pitt (2018) correlated PMMH.
function _sp_sorted_systematic_resample_u(w::Vector{Float64},
                                          keys::Vector{Float64},
                                          u_raw::Float64)::Vector{Int}
    M = length(w)
    perm = sortperm(keys)
    w_ord = Float64[w[perm[m]] for m in 1:M]
    last_pos = findlast(>(0.0), w_ord)
    last_pos === nothing && throw(ArgumentError("Cannot resample from all-zero weights."))
    u0 = u_raw / M
    idx = Vector{Int}(undef, M)
    cdf = 0.0
    j = 0
    @inbounds for m in 1:M
        u = u0 + (m - 1) / M
        while j < last_pos && cdf <= u
            j += 1
            cdf += w_ord[j]
        end
        idx[m] = perm[j]
    end
    return idx
end

@inline function _sp_particle_sort_key(st::ForwardSIR)::Float64
    s_i = 0.0
    s_s = 0.0
    @inbounds for i in 1:st.N
        s_i += st.a[i]
        s_s += Float64(i) * st.s[i]
    end
    return s_i + 1e-6 * s_s / max(1.0, Float64(st.N * st.N))
end

# ---------------------------------------------------------------------------
# Extension 1: Multi-Stage Erlang ForwardSEIR & Exact SEIR RBPF
# ---------------------------------------------------------------------------

"""
    StageTestObs(step, node, likelihood::Vector{Float64})
    StageTestObs(step, node, positive::Bool, n_E::Integer, n_I::Integer;
                 sensitivity = 0.9, specificity = 0.99, target = :I,
                 positive_stages = nothing)

Individual-level diagnostic observation for a multi-stage Erlang SEIR model
with `K_states = 2 + n_E + n_I` ordered stages:
`1 = S`, `2:(1+n_E) = E_1..E_{n_E}`, `(2+n_E):(1+n_E+n_I) = I_1..I_{n_I}`,
`2+n_E+n_I = R`.

- `target = :I` (default): detects all infectious stages `I_1..I_{n_I}`.
- `target = :E_or_I`: detects all exposed and infectious stages `E_1..E_{n_E}, I_1..I_{n_I}`.
- `target = :R`: detects recovered `R`.
- `target = :IR`: detects `I_1..I_{n_I}` and `R`.
- `positive_stages`: optional explicit collection of stage indices in `1:K_states`
  that count as test-target states (e.g., late exposed `E_{n_E}` plus `I_1..I_{n_I}`).
"""
struct StageTestObs
    step::Int
    node::Int
    likelihood::Vector{Float64}
    function StageTestObs(step::Integer, node::Integer, likelihood::AbstractVector{<:Real})
        st = Int(step)
        nd = Int(node)
        st >= 0 || throw(ArgumentError("step must be >= 0; got $step."))
        nd >= 1 || throw(ArgumentError("node must be >= 1; got $node."))
        lv = Float64.(collect(likelihood))
        (length(lv) >= 3 && all(x -> isfinite(x) && x >= 0.0, lv)) ||
            throw(ArgumentError("likelihood must have length >= 3 with finite non-negative entries."))
        return new(st, nd, lv)
    end
end

function StageTestObs(step::Integer, node::Integer, positive::Bool,
                      n_E::Integer, n_I::Integer;
                      sensitivity::Real = 0.9, specificity::Real = 0.99,
                      target::Symbol = :I, positive_stages = nothing)
    nE = Int(n_E); nI = Int(n_I)
    (nE >= 0 && nI >= 1) || throw(ArgumentError("Require n_E >= 0 and n_I >= 1."))
    K_st = 2 + nE + nI
    se = Float64(sensitivity); sp = Float64(specificity)
    (isfinite(se) && 0.0 <= se <= 1.0 && isfinite(sp) && 0.0 <= sp <= 1.0) ||
        throw(ArgumentError("sensitivity and specificity must lie in [0, 1]."))
    tgt_set = if positive_stages !== nothing
        s = Set{Int}(Int.(collect(positive_stages)))
        for idx in s
            (1 <= idx <= K_st) || throw(BoundsError(1:K_st, idx))
        end
        s
    elseif target === :I
        Set{Int}((2 + nE):(1 + nE + nI))
    elseif target === :E_or_I
        Set{Int}(2:(1 + nE + nI))
    elseif target === :R
        Set{Int}([K_st])
    elseif target === :IR
        Set{Int}((2 + nE):K_st)
    else
        throw(ArgumentError("target must be :I, :E_or_I, :R, or :IR; got :$target."))
    end
    p_tgt = positive ? se : (1.0 - se)
    p_non = positive ? (1.0 - sp) : sp
    lik = Float64[(s in tgt_set) ? p_tgt : p_non for s in 1:K_st]
    return StageTestObs(step, node, lik)
end

"""
    ForwardSEIR

Exact Forward Rao–Blackwell probability-valued agent simulator for discrete-time
multi-stage network SEIR (`S`, `E_1..E_{n_E}`, `I_1..I_{n_I}`, `R`; discrete-time
Erlang analogue with geometric per-stage / negative-binomial compartment residence
times). Maintains the exact conditional product distribution `∏_i π_i(t)` on the
`(2 + n_E + n_I)`-simplex:
- All infectious stages `I_1..I_{n_I}` transmit with edge probability `P[i, j]`.
- When an uncertain node emits a non-empty offer set, Bayes' rule conditions on
  `X_j ∈ {I_1..I_{n_I}}` while keeping the relative stage distribution across
  `I_1..I_{n_I}` fully Rao–Blackwellized.
- Reduces identically to `ForwardSIR` when `n_E == 0, n_I == 1`.
"""
mutable struct ForwardSEIR
    N::Int
    n_E::Int
    n_I::Int
    K_states::Int
    out_nbrs::Vector{Vector{Int}}
    out_vals::Vector{Vector{Float64}}
    out_log_q_all::Vector{Float64}
    out_suf_log_q::Vector{Vector{Float64}}
    p_E::Vector{Float64}
    p_I::Vector{Float64}
    probs::Matrix{Float64}       # (K_states × N) column-major for fast per-node slices
    step::Int
    _hit::BitVector
    _log_pressure::Vector{Float64}
    _tilde::Matrix{Float64}
end

function ForwardSEIR(P::AbstractMatrix{<:Real},
                     p_E::AbstractVector{<:Real},
                     p_I::AbstractVector{<:Real},
                     founders::AbstractVector{<:Integer};
                     n_E::Integer = 1,
                     n_I::Integer = 2,
                     prior = nothing)
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    nE = Int(n_E); nI = Int(n_I)
    (nE >= 0 && nI >= 1) ||
        throw(ArgumentError("ForwardSEIR requires n_E >= 0 and n_I >= 1; got n_E=$n_E, n_I=$n_I."))
    pEf = nE > 0 ? _sp_validate_rec_probs(p_E, N) : zeros(Float64, N)
    pIf = _sp_validate_rec_probs(p_I, N)
    pi0 = _sp_build_seir_prior(N, nE, nI, founders, prior)
    adj = _sp_sparse_adj(Pf)

    out_log_q_all = Vector{Float64}(undef, N)
    out_suf_log_q = Vector{Vector{Float64}}(undef, N)
    for j in 1:N
        probs = adj.out_vals[j]
        d = length(probs)
        suf = Vector{Float64}(undef, d)
        acc = 0.0
        for k in d:-1:1
            suf[k] = acc
            acc += _sp_log1m(probs[k])
        end
        out_log_q_all[j] = acc
        out_suf_log_q[j] = suf
    end

    K_st = 2 + nE + nI
    return ForwardSEIR(N, nE, nI, K_st, adj.out_nbrs, adj.out_vals,
                       out_log_q_all, out_suf_log_q, pEf, pIf, pi0, 0,
                       falses(N), zeros(Float64, N), zeros(Float64, K_st, N))
end

function Base.copy(st::ForwardSEIR)::ForwardSEIR
    return ForwardSEIR(st.N, st.n_E, st.n_I, st.K_states,
                       st.out_nbrs, st.out_vals, st.out_log_q_all, st.out_suf_log_q,
                       st.p_E, st.p_I, copy(st.probs), st.step,
                       falses(st.N), zeros(Float64, st.N), zeros(Float64, st.K_states, st.N))
end

function _sp_copy_seir!(dst::ForwardSEIR, src::ForwardSEIR)
    copyto!(dst.probs, src.probs)
    dst.step = src.step
    return dst
end

"""
    state_probabilities(st::ForwardSEIR) -> NamedTuple

Return compartment probabilities `(S, E, I, R, stages)` where `E` and `I` sum
over all latent and infectious Erlang stages respectively and `stages` is the
`(N × K_states)` stage-probability matrix.
"""
function state_probabilities(st::ForwardSEIR)
    N = st.N; nE = st.n_E; nI = st.n_I; K_st = st.K_states
    S = Vector{Float64}(undef, N)
    E = zeros(Float64, N)
    I = zeros(Float64, N)
    R = Vector{Float64}(undef, N)
    @inbounds for i in 1:N
        S[i] = st.probs[1, i]
        for s in 2:(1 + nE)
            E[i] += st.probs[s, i]
        end
        for s in (2 + nE):(1 + nE + nI)
            I[i] += st.probs[s, i]
        end
        R[i] = st.probs[K_st, i]
    end
    return (S = S, E = E, I = I, R = R, stages = permutedims(st.probs))
end

"""
    advance_state!(st::ForwardSEIR, rng::AbstractRNG = Random.default_rng();
                   isolated::Union{Nothing, BitVector} = nothing) -> ForwardSEIR

Advance a multi-stage Erlang `ForwardSEIR` state by one exact Rao–Blackwellized
discrete-time step in place.
"""
function advance_state!(st::ForwardSEIR, rng::AbstractRNG = Random.default_rng();
                        isolated::Union{Nothing, BitVector} = nothing)::ForwardSEIR
    N = st.N; nE = st.n_E; nI = st.n_I; K_st = st.K_states
    if isolated !== nothing && length(isolated) != N
        throw(DimensionMismatch("isolated mask has length $(length(isolated)); expected $N."))
    end
    i_start = 2 + nE
    i_end   = 1 + nE + nI
    hit = st._hit
    log_pressure = st._log_pressure
    tilde = st._tilde

    fill!(hit, false)
    fill!(log_pressure, 0.0)
    copyto!(tilde, st.probs)

    @inbounds for j in 1:N
        isolated !== nothing && isolated[j] && continue
        aj = 0.0
        for s in i_start:i_end
            aj += st.probs[s, j]
        end
        aj <= 0.0 && continue
        nbrs = st.out_nbrs[j]
        isempty(nbrs) && continue
        probs = st.out_vals[j]

        non_inf = st.probs[1, j] + st.probs[K_st, j]
        for s in 2:(1 + nE)
            non_inf += st.probs[s, j]
        end

        if non_inf <= 0.0
            # Certainly infectious (in {I_1..I_{n_I}}): integrate analytically
            for k in eachindex(nbrs)
                log_pressure[nbrs[k]] += _sp_log1m(probs[k])
            end
        else
            lq_all = st.out_log_q_all[j]
            q_all = exp(lq_all)
            p_any = aj * _sp_one_minus_exp(lq_all)
            if p_any <= 0.0 || rand(rng) >= p_any
                # Silence: Bayes update scales I stages by q_all / Z and non-I by 1 / Z
                Z = non_inf + aj * q_all
                if Z > 0.0
                    invZ = 1.0 / Z
                    tilde[1, j] = st.probs[1, j] * invZ
                    for s in 2:(1 + nE)
                        tilde[s, j] = st.probs[s, j] * invZ
                    end
                    q_invZ = q_all * invZ
                    for s in i_start:i_end
                        tilde[s, j] = st.probs[s, j] * q_invZ
                    end
                    tilde[K_st, j] = st.probs[K_st, j] * invZ
                end
            else
                # Non-empty offer set: j is certainly in {I_1..I_{n_I}}, preserving relative stage distribution
                tilde[1, j] = 0.0
                for s in 2:(1 + nE)
                    tilde[s, j] = 0.0
                end
                inv_a = 1.0 / aj
                for s in i_start:i_end
                    tilde[s, j] = st.probs[s, j] * inv_a
                end
                tilde[K_st, j] = 0.0
                _sp_sample_nonempty_offers!(hit, nbrs, probs, st.out_suf_log_q[j], rng)
            end
        end
    end

    # Stage transitions per node (independent given offers/pressure)
    @inbounds for i in 1:N
        is_iso = isolated !== nothing && isolated[i]
        ei = is_iso ? 1.0 : (hit[i] ? 0.0 : exp(log_pressure[i]))
        one_minus_ei = is_iso ? 0.0 : (hit[i] ? 1.0 : _sp_one_minus_exp(log_pressure[i]))
        pe = st.p_E[i]
        pi_rate = st.p_I[i]
        s_old = tilde[1, i]
        new_inf = s_old * one_minus_ei

        st.probs[1, i] = s_old * ei
        if nE > 0
            st.probs[2, i] = tilde[2, i] * (1.0 - pe) + new_inf
            for m in 2:nE
                st.probs[1 + m, i] = tilde[1 + m, i] * (1.0 - pe) + tilde[m, i] * pe
            end
            st.probs[i_start, i] = tilde[i_start, i] * (1.0 - pi_rate) + tilde[1 + nE, i] * pe
        else
            st.probs[i_start, i] = tilde[i_start, i] * (1.0 - pi_rate) + new_inf
        end
        for m in 2:nI
            idx = i_start + m - 1
            st.probs[idx, i] = tilde[idx, i] * (1.0 - pi_rate) + tilde[idx - 1, i] * pi_rate
        end
        st.probs[K_st, i] = tilde[K_st, i] + tilde[i_end, i] * pi_rate
        _sp_normalize_simplex!(@view st.probs[:, i])
    end

    st.step += 1
    return st
end

function _sp_decode_base!(x::Vector{Int}, idx::Int, N::Int, base::Int)
    v = idx - 1
    @inbounds for i in 1:N
        x[i] = v % base
        v ÷= base
    end
    return x
end

function _sp_exact_seir_step!(p_next::Vector{Float64}, p_cur::Vector{Float64},
                              in_nbrs::Vector{Vector{Int}}, in_vals::Vector{Vector{Float64}},
                              p_E::Vector{Float64}, p_I::Vector{Float64},
                              n_E::Int, n_I::Int, powB::Vector{Int}, N::Int)
    K_st = 2 + n_E + n_I
    i_start0 = 1 + n_E         # 0-based state index of I_1
    i_end0   = n_E + n_I       # 0-based state index of I_{n_I}
    r_idx0   = K_st - 1        # 0-based state index of R
    fill!(p_next, 0.0)
    x = Vector{Int}(undef, N)
    p_stay = Vector{Float64}(undef, N)
    p_move = Vector{Float64}(undef, N)
    branch_nodes = Int[]
    sizehint!(branch_nodes, N)

    @inbounds for idx in eachindex(p_cur)
        prob = p_cur[idx]
        prob == 0.0 && continue
        _sp_decode_base!(x, idx, N, K_st)
        empty!(branch_nodes)
        base_idx = 1
        for i in 1:N
            xi = x[i]
            if xi == 0
                lsurv = 0.0
                nbrs = in_nbrs[i]
                vals = in_vals[i]
                for k in eachindex(nbrs)
                    xj = x[nbrs[k]]
                    if i_start0 <= xj <= i_end0
                        lsurv += _sp_log1m(vals[k])
                    end
                end
                if lsurv == 0.0
                    # Certainly stays S (0)
                elseif lsurv == -Inf
                    base_idx += powB[i]   # Certainly advances to state 1 (E_1 if nE>0 else I_1)
                else
                    p_stay[i] = exp(lsurv)
                    p_move[i] = -expm1(lsurv)
                    push!(branch_nodes, i)
                end
            elseif xi < r_idx0
                base_idx += xi * powB[i]
                rate = xi < i_start0 ? p_E[i] : p_I[i]
                if rate <= 0.0
                    # stays xi
                elseif rate >= 1.0
                    base_idx += powB[i]
                else
                    p_stay[i] = 1.0 - rate
                    p_move[i] = rate
                    push!(branch_nodes, i)
                end
            else
                base_idx += r_idx0 * powB[i]
            end
        end

        nb = length(branch_nodes)
        if nb == 0
            p_next[base_idx] += prob
        else
            n_mask = 1 << nb
            for mask in 0:(n_mask - 1)
                w = prob
                t_idx = base_idx
                for b in 1:nb
                    nd = branch_nodes[b]
                    if ((mask >> (b - 1)) & 1) == 1
                        w *= p_move[nd]
                        t_idx += powB[nd]
                    else
                        w *= p_stay[nd]
                    end
                end
                p_next[t_idx] += w
            end
        end
    end
    return p_next
end

"""
    exact_discrete_seir_hmm_filter(P, p_E, p_I, founders, K, observations;
                                   n_E = 1, n_I = 2, prior = nothing,
                                   max_states = 30_000)

Exact brute-force `(2 + n_E + n_I)^N` HMM oracle for multi-stage Erlang
discrete-time network SEIR under `StageTestObs` observations. Returns
`(steps, S, E, I, R, log_evidence, step_log_evidence, collapsed_at)`.
"""
function exact_discrete_seir_hmm_filter(P::AbstractMatrix{<:Real},
                                        p_E::AbstractVector{<:Real},
                                        p_I::AbstractVector{<:Real},
                                        founders::AbstractVector{<:Integer},
                                        K::Integer,
                                        observations::AbstractVector{StageTestObs};
                                        n_E::Integer = 1,
                                        n_I::Integer = 2,
                                        prior = nothing,
                                        max_states::Int = 30_000)
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    nE = Int(n_E); nI = Int(n_I)
    (nE >= 0 && nI >= 1) || throw(ArgumentError("Require n_E >= 0 and n_I >= 1."))
    K_st = 2 + nE + nI
    pEf = nE > 0 ? _sp_validate_rec_probs(p_E, N) : zeros(Float64, N)
    pIf = _sp_validate_rec_probs(p_I, N)
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    n_states = _sp_checked_pow(K_st, N, max_states, "exact_discrete_seir_hmm_filter")

    by_step = [StageTestObs[] for _ in 0:Ki]
    for o in observations
        (0 <= o.step <= Ki) || throw(ArgumentError("Observation step $(o.step) out of 0:$Ki."))
        (1 <= o.node <= N) || throw(BoundsError(1:N, o.node))
        (length(o.likelihood) == K_st && all(v -> isfinite(v) && v >= 0.0, o.likelihood)) ||
            throw(ArgumentError("StageTestObs likelihood must have length $K_st with finite non-negative entries."))
        push!(by_step[o.step + 1], o)
    end

    pi0 = _sp_build_seir_prior(N, nE, nI, founders, prior)
    adj = _sp_sparse_adj(Pf)
    powB = [K_st^(i - 1) for i in 1:N]

    p_cur = Vector{Float64}(undef, n_states)
    p_nxt = zeros(Float64, n_states)
    x = Vector{Int}(undef, N)
    @inbounds for idx in 1:n_states
        _sp_decode_base!(x, idx, N, K_st)
        w = 1.0
        for i in 1:N
            w *= pi0[x[i] + 1, i]
            w == 0.0 && break
        end
        p_cur[idx] = w
    end

    S = zeros(Float64, Ki + 1, N)
    E = zeros(Float64, Ki + 1, N)
    I = zeros(Float64, Ki + 1, N)
    R = zeros(Float64, Ki + 1, N)
    step_le = zeros(Float64, Ki + 1)
    total_le = 0.0
    collapsed_at::Union{Nothing, Int} = nothing
    i_start0 = 1 + nE
    i_end0   = nE + nI

    for k in 0:Ki
        if k > 0
            _sp_exact_seir_step!(p_nxt, p_cur, adj.in_nbrs, adj.in_vals, pEf, pIf, nE, nI, powB, N)
            p_cur, p_nxt = p_nxt, p_cur
        end
        obs_k = by_step[k + 1]
        if !isempty(obs_k)
            Z = 0.0
            @inbounds for idx in 1:n_states
                prob = p_cur[idx]
                prob == 0.0 && continue
                _sp_decode_base!(x, idx, N, K_st)
                lik = 1.0
                for o in obs_k
                    lik *= o.likelihood[Int(x[o.node]) + 1]
                    lik == 0.0 && break
                end
                val = prob * lik
                p_cur[idx] = val
                Z += val
            end
            if Z <= 0.0
                collapsed_at = k
                step_le[k + 1] = -Inf
                for r_rem in (k + 2):(Ki + 1)
                    step_le[r_rem] = NaN
                end
                total_le = -Inf
                for r_rem in (k + 1):(Ki + 1), i in 1:N
                    S[r_rem, i] = NaN; E[r_rem, i] = NaN; I[r_rem, i] = NaN; R[r_rem, i] = NaN
                end
                break
            else
                step_le[k + 1] = log(Z)
                total_le += step_le[k + 1]
                invZ = 1.0 / Z
                @inbounds for idx in 1:n_states
                    p_cur[idx] *= invZ
                end
            end
        end
        row = k + 1
        @inbounds for idx in 1:n_states
            prob = p_cur[idx]
            prob == 0.0 && continue
            _sp_decode_base!(x, idx, N, K_st)
            for i in 1:N
                xi = Int(x[i])
                if xi == 0
                    S[row, i] += prob
                elseif xi < i_start0
                    E[row, i] += prob
                elseif xi <= i_end0
                    I[row, i] += prob
                else
                    R[row, i] += prob
                end
            end
        end
    end

    return (steps = collect(0:Ki), S = S, E = E, I = I, R = R,
            log_evidence = total_le, step_log_evidence = step_le,
            collapsed_at = collapsed_at)
end

"""
    RBPFSEIRResult

Output of `rbpf_seir_filter`: compartment marginals `(S, E, I, R)` (`(K+1) × N`),
full stage marginals `stages` (`(K+1) × N × K_states`), unbiased marginal
likelihood estimate `exp(log_evidence)`, ESS trajectory, and collapse status.
"""
struct RBPFSEIRResult
    steps::Vector{Int}
    S::Matrix{Float64}
    E::Matrix{Float64}
    I::Matrix{Float64}
    R::Matrix{Float64}
    stages::Array{Float64, 3}
    n_E::Int
    n_I::Int
    log_evidence::Float64
    step_log_evidence::Vector{Float64}
    ess::Vector{Float64}
    resampled_steps::Vector{Int}
    n_particles::Int
    collapsed_at::Union{Nothing, Int}
end

function Base.show(io::IO, res::RBPFSEIRResult)
    print(io, "RBPFSEIRResult(n_E=", res.n_E, ", n_I=", res.n_I,
          ", M=", res.n_particles,
          ", log_evidence=", round(res.log_evidence; digits = 4),
          ", min_ess=", round(minimum(res.ess); digits = 2), ")")
end

"""
    rbpf_seir_filter(P, p_E, p_I, founders, K, observations;
                     n_E = 1, n_I = 2, n_particles = 256,
                     ess_threshold = 0.5, seed = 1, prior = nothing) -> RBPFSEIRResult

Exact Rao–Blackwellized Particle Filter on multi-stage Erlang `ForwardSEIR`
particles under individual-level `StageTestObs` observations. Preserves the
exact conditional product distribution `∏_i π_i^{(m)}(t)` on the
`(2 + n_E + n_I)`-simplex and yields an unbiased marginal likelihood estimator
`exp(log_evidence)`.
"""
function rbpf_seir_filter(P::AbstractMatrix{<:Real},
                          p_E::AbstractVector{<:Real},
                          p_I::AbstractVector{<:Real},
                          founders::AbstractVector{<:Integer},
                          K::Integer,
                          observations::AbstractVector{StageTestObs};
                          n_E::Integer = 1,
                          n_I::Integer = 2,
                          n_particles::Integer = 256,
                          ess_threshold::Real = 0.5,
                          seed::Integer = 1,
                          prior = nothing)::RBPFSEIRResult
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    nE = Int(n_E); nI = Int(n_I)
    (nE >= 0 && nI >= 1) || throw(ArgumentError("Require n_E >= 0 and n_I >= 1."))
    K_st = 2 + nE + nI
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    M = Int(n_particles)
    M >= 1 || throw(ArgumentError("n_particles must be >= 1; got $n_particles."))
    τ = Float64(ess_threshold)
    (isfinite(τ) && 0.0 <= τ <= 1.0) ||
        throw(ArgumentError("ess_threshold must lie in [0, 1]; got $ess_threshold."))

    by_step = [StageTestObs[] for _ in 0:Ki]
    for o in observations
        (0 <= o.step <= Ki) || throw(ArgumentError("Observation step $(o.step) out of 0:$Ki."))
        (1 <= o.node <= N) || throw(BoundsError(1:N, o.node))
        (length(o.likelihood) == K_st && all(v -> isfinite(v) && v >= 0.0, o.likelihood)) ||
            throw(ArgumentError("StageTestObs likelihood must have length $K_st with finite non-negative entries."))
        push!(by_step[o.step + 1], o)
    end

    base = ForwardSEIR(Pf, p_E, p_I, founders; n_E = nE, n_I = nI, prior = prior)
    particles = [copy(base) for _ in 1:M]
    scratch   = [copy(base) for _ in 1:M]
    log_w = fill(-log(Float64(M)), M)
    w = fill(1.0 / M, M)

    S = zeros(Float64, Ki + 1, N)
    E = zeros(Float64, Ki + 1, N)
    I = zeros(Float64, Ki + 1, N)
    R = zeros(Float64, Ki + 1, N)
    stages = zeros(Float64, Ki + 1, N, K_st)
    step_le = zeros(Float64, Ki + 1)
    ess_vec = zeros(Float64, Ki + 1)
    resampled_steps = Int[]
    total_le = 0.0
    collapsed_at::Union{Nothing, Int} = nothing
    i_start = 2 + nE
    i_end   = 1 + nE + nI

    rng = MersenneTwister(seed)

    for k in 0:Ki
        if k > 0
            for m in 1:M
                advance_state!(particles[m], rng)
            end
        end

        obs_k = by_step[k + 1]
        if !isempty(obs_k)
            @inbounds for m in 1:M
                isfinite(log_w[m]) || continue
                pm = particles[m]
                dl = 0.0
                for o in obs_k
                    nd = o.node
                    lik = o.likelihood
                    Z = 0.0
                    for s in 1:K_st
                        Z += pm.probs[s, nd] * lik[s]
                    end
                    if Z <= 0.0
                        dl = -Inf
                        break
                    end
                    dl += log(Z)
                    invZ = 1.0 / Z
                    for s in 1:K_st
                        pm.probs[s, nd] *= lik[s] * invZ
                    end
                end
                log_w[m] += dl
            end

            lse = _sp_logsumexp(log_w)
            if !isfinite(lse)
                collapsed_at = k
                step_le[k + 1] = -Inf
                for r_rem in (k + 2):(Ki + 1)
                    step_le[r_rem] = NaN
                end
                total_le = -Inf
                fill!(w, 0.0)
                for r_rem in (k + 1):(Ki + 1)
                    ess_vec[r_rem] = 0.0
                    for i in 1:N
                        S[r_rem, i] = NaN; E[r_rem, i] = NaN; I[r_rem, i] = NaN; R[r_rem, i] = NaN
                        for s in 1:K_st
                            stages[r_rem, i, s] = NaN
                        end
                    end
                end
                break
            end
            step_le[k + 1] = lse
            total_le += lse
            @inbounds for m in 1:M
                log_w[m] -= lse
                w[m] = exp(log_w[m])
            end
        end

        sum_w2 = 0.0
        @inbounds for m in 1:M
            sum_w2 += w[m] * w[m]
        end
        ess_vec[k + 1] = sum_w2 > 0.0 ? min(Float64(M), 1.0 / sum_w2) : 0.0

        row = k + 1
        @inbounds for m in 1:M
            wm = w[m]
            wm == 0.0 && continue
            pm = particles[m]
            for i in 1:N
                for s in 1:K_st
                    stages[row, i, s] += wm * pm.probs[s, i]
                end
            end
        end
        @inbounds for i in 1:N
            S[row, i] = stages[row, i, 1]
            esum = 0.0
            for s in 2:(1 + nE); esum += stages[row, i, s]; end
            E[row, i] = esum
            isum = 0.0
            for s in i_start:i_end; isum += stages[row, i, s]; end
            I[row, i] = isum
            R[row, i] = stages[row, i, K_st]
        end

        if k < Ki && ess_vec[k + 1] < τ * M - 1e-12 * M && ess_vec[k + 1] > 0.0
            anc = _sp_systematic_resample(w, rng)
            for m in 1:M
                _sp_copy_seir!(scratch[m], particles[anc[m]])
            end
            particles, scratch = scratch, particles
            fill!(log_w, -log(Float64(M)))
            fill!(w, 1.0 / M)
            push!(resampled_steps, k)
        end
    end

    return RBPFSEIRResult(collect(0:Ki), S, E, I, R, stages, nE, nI,
                          total_le, step_le, ess_vec, resampled_steps, M, collapsed_at)
end

# ---------------------------------------------------------------------------
# Extension 2: Correlated / Block-Correlated PMMH
# (Deligiannidis, Doucet & Pitt 2018)
# ---------------------------------------------------------------------------

# Fixed-topology deterministic RBPF evaluator driven by standard normal auxiliary
# vector U ∈ R^D (mapped via Φ to Uniform(0, 1)) with sorted systematic resampling.
function _sp_correlated_rbpf_eval(P::Matrix{Float64},
                                  rec::Vector{Float64},
                                  founders::AbstractVector{<:Integer},
                                  K::Int,
                                  by_step::Vector{Vector{IndividualTestObs}},
                                  edge_id_map::Dict{Tuple{Int, Int}, Int},
                                  n_edges_max::Int,
                                  M::Int,
                                  τ::Float64,
                                  prior,
                                  U::Vector{Float64})
    N = size(P, 1)
    base = ForwardSIR(P, rec, founders; prior = prior)
    # Map each node's outgoing edges to fixed global edge IDs in 1:n_edges_max
    out_eids = Vector{Vector{Int}}(undef, N)
    for j in 1:N
        nbrs = base.out_nbrs[j]
        eids = Vector{Int}(undef, length(nbrs))
        for k in eachindex(nbrs)
            eids[k] = edge_id_map[(nbrs[k], j)]
        end
        out_eids[j] = eids
    end

    particles = [copy(base) for _ in 1:M]
    scratch   = [copy(base) for _ in 1:M]
    log_w = fill(-log(Float64(M)), M)
    w = fill(1.0 / M, M)
    keys = Vector{Float64}(undef, M)
    u_edges = Vector{Float64}(undef, n_edges_max)
    stride_particle = N + n_edges_max
    stride_step = M * stride_particle + 1

    total_le = 0.0
    min_ess = Float64(M)

    for k in 0:K
        if k > 0
            step_off = (k - 1) * stride_step
            for m in 1:M
                pm = particles[m]
                p_off = step_off + (m - 1) * stride_particle
                hit = pm._hit
                lp = pm._log_pressure
                s_t = pm._s_tilde; a_t = pm._a_tilde; r_t = pm._r_tilde
                fill!(hit, false)
                fill!(lp, 0.0)
                copyto!(s_t, pm.s); copyto!(a_t, pm.a); copyto!(r_t, pm.r)

                @inbounds for j in 1:N
                    aj = pm.a[j]
                    aj <= 0.0 && continue
                    nbrs = pm.out_nbrs[j]
                    isempty(nbrs) && continue
                    probs = pm.out_vals[j]
                    if pm.s[j] <= 0.0 && pm.r[j] <= 0.0
                        for idx_e in eachindex(nbrs)
                            lp[nbrs[idx_e]] += _sp_log1m(probs[idx_e])
                        end
                    else
                        lq_all = pm.out_log_q_all[j]
                        q_all = exp(lq_all)
                        p_any = aj * _sp_one_minus_exp(lq_all)
                        u_trig = _sp_normcdf(U[p_off + j])
                        if p_any <= 0.0 || u_trig >= p_any
                            Z = (1.0 - aj) + aj * q_all
                            if Z > 0.0
                                invZ = 1.0 / Z
                                s_t[j] = pm.s[j] * invZ
                                a_t[j] = (aj * q_all) * invZ
                                r_t[j] = pm.r[j] * invZ
                            end
                        else
                            s_t[j] = 0.0; a_t[j] = 1.0; r_t[j] = 0.0
                            eids = out_eids[j]
                            for idx_e in eachindex(eids)
                                eid = eids[idx_e]
                                u_edges[eid] = _sp_normcdf(U[p_off + N + eid])
                            end
                            _sp_sample_nonempty_offers_u!(hit, nbrs, probs,
                                                          pm.out_suf_log_q[j], eids, u_edges)
                        end
                    end
                end

                @inbounds for i in 1:N
                    ei = hit[i] ? 0.0 : exp(lp[i])
                    one_minus_ei = hit[i] ? 1.0 : _sp_one_minus_exp(lp[i])
                    gi = pm.rec[i]
                    sn, an, rn = _sp_normalize_triple(
                        s_t[i] * ei,
                        a_t[i] * (1.0 - gi) + s_t[i] * one_minus_ei,
                        r_t[i] + a_t[i] * gi
                    )
                    pm.s[i] = sn; pm.a[i] = an; pm.r[i] = rn
                end
                pm.step += 1
            end
        end

        obs_k = by_step[k + 1]
        if !isempty(obs_k)
            @inbounds for m in 1:M
                isfinite(log_w[m]) || continue
                pm = particles[m]
                dl = 0.0
                for o in obs_k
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
                log_w[m] += dl
            end
            lse = _sp_logsumexp(log_w)
            if !isfinite(lse)
                return (log_evidence = -Inf, min_ess = 0.0)
            end
            total_le += lse
            @inbounds for m in 1:M
                log_w[m] -= lse
                w[m] = exp(log_w[m])
            end
        end

        sum_w2 = 0.0
        @inbounds for m in 1:M
            sum_w2 += w[m] * w[m]
        end
        ess_k = sum_w2 > 0.0 ? min(Float64(M), 1.0 / sum_w2) : 0.0
        min_ess = min(min_ess, ess_k)

        if k < K && ess_k < τ * M - 1e-12 * M && ess_k > 0.0
            @inbounds for m in 1:M
                keys[m] = _sp_particle_sort_key(particles[m])
            end
            # Step 0 resampling (if obs at step 0) uses the tail slot at index end
            u_res_idx = k == 0 ? length(U) : (k * stride_step)
            u_res = _sp_normcdf(U[u_res_idx])
            anc = _sp_sorted_systematic_resample_u(w, keys, u_res)
            for m in 1:M
                _sp_copy_state!(scratch[m], particles[anc[m]])
            end
            particles, scratch = scratch, particles
            fill!(log_w, -log(Float64(M)))
            fill!(w, 1.0 / M)
        end
    end

    return (log_evidence = total_le, min_ess = min_ess)
end

"""
    correlated_rbpf_pmmh(param_to_model, log_prior, theta0, support_mask,
                         founders, K, observations;
                         rho = 0.95, proposal_sd = 0.2, n_iter = 500,
                         burnin = 100, n_particles = 32, ess_threshold = 0.5,
                         transform = identity, param_names = nothing,
                         init_retries = 20, seed = 1) -> RBPFPMMHResult

Exact Correlated Pseudo-Marginal Metropolis–Hastings (Deligiannidis, Doucet &
Pitt 2018) on `ForwardSIR`-RBPF using Crank–Nicolson auxiliary updates
`U* = ρ U + √(1 - ρ²) ε` (`U ~ N(0, I)`) and sorted systematic resampling.

- `support_mask`: `N × N` Boolean or numeric matrix marking all directed edges
  that may have nonzero `P[i, j]` across parameter proposals (fixed edge-to-slot
  alignment preserves high positive likelihood correlation across proposals).
- `rho ∈ [0, 1)`: Crank–Nicolson correlation (`rho = 0.0` recovers standard
  independent PMMH; `rho ∈ [0.9, 0.99]` dramatically reduces `Var(Δ log L̂)`
  and allows exact mixing with far fewer particles).
"""
function correlated_rbpf_pmmh(param_to_model,
                              log_prior,
                              theta0::AbstractVector{<:Real},
                              support_mask::AbstractMatrix,
                              founders::AbstractVector{<:Integer},
                              K::Integer,
                              observations::AbstractVector{IndividualTestObs};
                              rho::Real = 0.95,
                              proposal_sd = 0.2,
                              n_iter::Integer = 500,
                              burnin::Integer = 100,
                              n_particles::Integer = 32,
                              ess_threshold::Real = 0.5,
                              transform = identity,
                              param_names = nothing,
                              init_retries::Integer = 20,
                              seed::Integer = 1)::RBPFPMMHResult
    ρ = Float64(rho)
    (isfinite(ρ) && 0.0 <= ρ < 1.0) ||
        throw(ArgumentError("rho must lie in [0, 1); got $rho."))
    θ_cur = Float64.(collect(theta0))
    d = length(θ_cur)
    (d >= 1 && all(isfinite, θ_cur)) || throw(ArgumentError("theta0 must be non-empty and finite."))
    ni = Int(n_iter); bi = Int(burnin)
    (ni >= 2 && 0 <= bi < ni) ||
        throw(ArgumentError("Require n_iter >= 2 and 0 <= burnin < n_iter."))
    M = Int(n_particles)
    M >= 1 || throw(ArgumentError("n_particles must be >= 1."))
    τ = Float64(ess_threshold)
    (isfinite(τ) && 0.0 <= τ <= 1.0) || throw(ArgumentError("ess_threshold must lie in [0, 1]."))
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0."))
    ir = Int(init_retries)
    ir >= 1 || throw(ArgumentError("init_retries must be >= 1."))

    N = size(support_mask, 1)
    (N >= 1 && size(support_mask, 2) == N) ||
        throw(ArgumentError("support_mask must be square and non-empty."))
    edge_id_map = Dict{Tuple{Int, Int}, Int}()
    for j in 1:N, i in 1:N
        i == j && continue
        if support_mask[i, j] != 0
            edge_id_map[(i, j)] = length(edge_id_map) + 1
        end
    end
    n_edges_max = length(edge_id_map)
    by_step = _sp_group_observations(observations, N, Ki)

    prop_sd = if proposal_sd isa Real
        s = Float64(proposal_sd)
        (isfinite(s) && s > 0.0) || throw(ArgumentError("proposal_sd must be > 0."))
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
        length(pv) == d_out || throw(ArgumentError("param_names length != transformed dimension $d_out."))
        pv
    end

    lp_cur = Float64(log_prior(copy(θ_cur)))
    isfinite(lp_cur) || throw(ArgumentError("Initial theta0 has non-finite log_prior = $lp_cur."))

    # Auxiliary standard normal vector U of fixed dimension D (extra +1 slot for step-0 resampling)
    D = Ki * (M * (N + n_edges_max) + 1) + 1
    rng = MersenneTwister(seed)
    U_cur = Vector{Float64}(undef, D)
    U_prop = Vector{Float64}(undef, D)

    function _validate_and_unpack(θ::Vector{Float64})
        P_raw, rec_raw, pr_raw = _sp_unpack_model_tuple(param_to_model(copy(θ)))
        Pf = _sp_validate_prob_matrix(P_raw)
        size(Pf, 1) == N || throw(DimensionMismatch("P size $(size(Pf)) does not match support_mask ($N, $N)."))
        @inbounds for j in 1:N, i in 1:N
            if Pf[i, j] > 0.0 && !haskey(edge_id_map, (i, j))
                throw(ArgumentError("P[$i, $j] > 0 is outside support_mask."))
            end
        end
        rf = _sp_validate_rec_probs(rec_raw, N)
        return (Pf, rf, pr_raw)
    end

    P0, rec0, pr0 = _validate_and_unpack(θ_cur)
    ll_cur = -Inf
    ess_cur = Inf
    for _ in 1:ir
        randn!(rng, U_cur)
        r0 = _sp_correlated_rbpf_eval(P0, rec0, founders, Ki, by_step,
                                      edge_id_map, n_edges_max, M, τ, pr0, U_cur)
        if isfinite(r0.log_evidence)
            ll_cur = r0.log_evidence
            ess_cur = r0.min_ess
            break
        end
    end
    isfinite(ll_cur) ||
        throw(ArgumentError("Initial theta0 produced -Inf log_evidence across $ir attempts."))

    scale_eps = sqrt(1.0 - ρ * ρ)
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
            @inbounds for idx in 1:D
                U_prop[idx] = ρ * U_cur[idx] + scale_eps * randn(rng)
            end
            P_p, rec_p, pr_p = _validate_and_unpack(θ_prop)
            r_p = _sp_correlated_rbpf_eval(P_p, rec_p, founders, Ki, by_step,
                                           edge_id_map, n_edges_max, M, τ, pr_p, U_prop)
            ll_prop = r_p.log_evidence
            if isfinite(ll_prop)
                log_alpha = (lp_prop + ll_prop) - (lp_cur + ll_cur)
                if log_alpha >= 0.0 || log(rand(rng)) < log_alpha
                    rep_prop = Float64.(collect(transform(copy(θ_prop))))
                    (length(rep_prop) == d_out && all(isfinite, rep_prop)) ||
                        throw(ArgumentError("transform(θ) must return a finite vector of constant length $d_out."))
                    copyto!(θ_cur, θ_prop)
                    copyto!(U_cur, U_prop)
                    copyto!(rep_cur, rep_prop)
                    lp_cur = lp_prop
                    ll_cur = ll_prop
                    ess_cur = r_p.min_ess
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
                          :correlated_rbpf, min_ess)
end

"""
    correlated_rbpf_pmmh_sir(A, founders, K, observations;
                             rho = 0.95, p_edge_prior = (1.0, 1.0),
                             p_rec_prior = (1.0, 1.0), fixed_rec = nothing,
                             init_p_edge = 0.3, init_p_rec = 0.3,
                             proposal_sd = 0.35, n_iter = 500, burnin = 100,
                             n_particles = 32, ess_threshold = 0.5,
                             prior = nothing, init_retries = 20, seed = 1) -> RBPFPMMHResult

Convenience Correlated RBPF-PMMH sampler for discrete network SIR on contact
weight matrix `A`, with exact logit-Beta Jacobians and Crank–Nicolson
correlation `rho ∈ [0, 1)`.
"""
function correlated_rbpf_pmmh_sir(A::AbstractMatrix{<:Real},
                                  founders::AbstractVector{<:Integer},
                                  K::Integer,
                                  observations::AbstractVector{IndividualTestObs};
                                  rho::Real = 0.95,
                                  p_edge_prior::Tuple{Real, Real} = (1.0, 1.0),
                                  p_rec_prior::Tuple{Real, Real} = (1.0, 1.0),
                                  fixed_rec = nothing,
                                  init_p_edge::Real = 0.3,
                                  init_p_rec::Real = 0.3,
                                  proposal_sd = 0.35,
                                  n_iter::Integer = 500,
                                  burnin::Integer = 100,
                                  n_particles::Integer = 32,
                                  ess_threshold::Real = 0.5,
                                  prior = nothing,
                                  init_retries::Integer = 20,
                                  seed::Integer = 1)::RBPFPMMHResult
    Af = _sp_validate_prob_matrix(A)
    N = size(Af, 1)
    support_mask = Af .> 0.0
    αe, βe = Float64(p_edge_prior[1]), Float64(p_edge_prior[2])
    (isfinite(αe) && isfinite(βe) && αe > 0.0 && βe > 0.0) ||
        throw(ArgumentError("p_edge_prior Beta(α, β) requires α > 0, β > 0."))
    pe0 = Float64(init_p_edge)
    (isfinite(pe0) && 0.0 < pe0 < 1.0) ||
        throw(ArgumentError("init_p_edge must lie strictly in (0, 1)."))

    if fixed_rec !== nothing
        rec_fixed = fixed_rec isa Real ?
            _sp_validate_rec_probs(fill(Float64(fixed_rec), N), N) :
            _sp_validate_rec_probs(fixed_rec, N)
        p2m = η -> (_sp_sigmoid(η[1]) .* Af, rec_fixed, prior)
        lp  = η -> _sp_logit_beta_logpdf(η[1], αe, βe)
        tr  = η -> Float64[_sp_sigmoid(η[1])]
        return correlated_rbpf_pmmh(p2m, lp, Float64[_sp_logit(pe0)], support_mask,
                                    founders, K, observations;
                                    rho = rho, proposal_sd = proposal_sd,
                                    n_iter = n_iter, burnin = burnin,
                                    n_particles = n_particles, ess_threshold = ess_threshold,
                                    transform = tr, param_names = [:p_edge],
                                    init_retries = init_retries, seed = seed)
    end

    αr, βr = Float64(p_rec_prior[1]), Float64(p_rec_prior[2])
    (isfinite(αr) && isfinite(βr) && αr > 0.0 && βr > 0.0) ||
        throw(ArgumentError("p_rec_prior Beta(α, β) requires α > 0, β > 0."))
    pr0 = Float64(init_p_rec)
    (isfinite(pr0) && 0.0 < pr0 < 1.0) ||
        throw(ArgumentError("init_p_rec must lie strictly in (0, 1)."))

    p2m = η -> (_sp_sigmoid(η[1]) .* Af, fill(_sp_sigmoid(η[2]), N), prior)
    lp  = η -> _sp_logit_beta_logpdf(η[1], αe, βe) + _sp_logit_beta_logpdf(η[2], αr, βr)
    tr  = η -> Float64[_sp_sigmoid(η[1]), _sp_sigmoid(η[2])]
    return correlated_rbpf_pmmh(p2m, lp, Float64[_sp_logit(pe0), _sp_logit(pr0)], support_mask,
                                founders, K, observations;
                                rho = rho, proposal_sd = proposal_sd,
                                n_iter = n_iter, burnin = burnin,
                                n_particles = n_particles, ess_threshold = ess_threshold,
                                transform = tr, param_names = [:p_edge, :p_rec],
                                init_retries = init_retries, seed = seed)
end

# ---------------------------------------------------------------------------
# Extension 3: Online SMC² (Joint Online Parameter + State Learning &
#              Parameter-Uncertain Active Surveillance)
# ---------------------------------------------------------------------------

function _sp_clone_online_filter(src::OnlineRBPFSurveillance)::OnlineRBPFSurveillance
    return OnlineRBPFSurveillance(
        src.N, src.P, src.rec, src.out_nbrs, src.out_vals, src.in_nbrs, src.in_vals,
        [copy(p) for p in src.particles], [copy(p) for p in src._scratch],
        copy(src.log_w), copy(src.w), copy(src.isolated),
        src.step, src.ess_threshold, src.log_evidence, src.collapsed_at
    )
end

function _sp_replay_online_filter(P::Matrix{Float64}, rec::Vector{Float64},
                                  founders::Vector{Int}, prior,
                                  M_x::Int, ess_x::Float64,
                                  batch_history::Vector{Vector{Tuple{Vector{IndividualTestObs}, Vector{Int}}}},
                                  n_steps::Int, rng::AbstractRNG)::OnlineRBPFSurveillance
    filt = OnlineRBPFSurveillance(P, rec, founders;
                                  n_particles = M_x, ess_threshold = ess_x,
                                  prior = prior)
    for k in 0:n_steps
        k > 0 && step_predict!(filt, rng)
        for (obs_b, iso_b) in batch_history[k + 1]
            assimilate_tests!(filt, obs_b, rng; isolate_nodes = iso_b)
            filt.collapsed_at !== nothing && return filt
        end
    end
    return filt
end

"""
    OnlineSMC2Surveillance(A, founders; n_theta = 64, n_state = 32,
                           p_edge_prior = (1.0, 1.0), p_rec_prior = (1.0, 1.0),
                           fixed_rec = nothing, ess_theta_threshold = 0.5,
                           ess_state_threshold = 0.5, rejuvenate_steps = 1,
                           rejuvenate_proposal_sd = nothing,
                           prior = nothing, seed = 1)

Online SMC² (Chopin, Jacob & Papaspiliopoulos 2013) combining an outer
parameter particle filter over `(p_edge, p_rec)` (or `p_edge` alone when
`fixed_rec !== nothing`) with inner `OnlineRBPFSurveillance` state filters.

- Initializes outer particles from the exact unclipped logit-Beta prior via
  independent log-Gamma draws.
- Performs exact incremental outer log-weight updates via each inner RBPF's
  `step_log_evidence`.
- When outer `ESS < ess_theta_threshold * n_theta`, applies zero-weight-proof
  systematic resampling followed by exact PMMH rejuvenation moves replaying the
  complete ordered batch history of observations & isolations `(y_{0:k}, D_{0:k})`,
  using either a fixed `rejuvenate_proposal_sd` or an exact sequential
  leave-one-out proposal scale (independent of the particle being updated).
"""
mutable struct OnlineSMC2Surveillance
    N::Int
    A::Matrix{Float64}
    founders::Vector{Int}
    prior::Union{Nothing, Matrix{Float64}}
    fixed_rec::Union{Nothing, Vector{Float64}}
    p_edge_prior::Tuple{Float64, Float64}
    p_rec_prior::Tuple{Float64, Float64}
    n_theta::Int
    n_state::Int
    ess_theta_threshold::Float64
    ess_state_threshold::Float64
    rejuvenate_steps::Int
    rejuvenate_proposal_sd::Union{Nothing, Vector{Float64}}
    # Outer parameter particles in unconstrained logit space (d × n_theta)
    thetas::Matrix{Float64}
    log_w::Vector{Float64}
    w::Vector{Float64}
    inners::Vector{OnlineRBPFSurveillance}
    isolated::BitVector
    step::Int
    batch_history::Vector{Vector{Tuple{Vector{IndividualTestObs}, Vector{Int}}}}
    log_evidence::Float64
    resample_count::Int
    rejuvenation_count::Int
    rejuvenation_accepts::Int
    rejuvenation_proposals::Int
    collapsed_at::Union{Nothing, Int}
end

function _sp_smc2_theta_to_model(smc2::OnlineSMC2Surveillance, η::AbstractVector{Float64})
    pe = _sp_sigmoid(η[1])
    P = pe .* smc2.A
    rec = smc2.fixed_rec === nothing ? fill(_sp_sigmoid(η[2]), smc2.N) : smc2.fixed_rec
    return (P, rec)
end

function _sp_smc2_log_prior(smc2::OnlineSMC2Surveillance, η::AbstractVector{Float64})::Float64
    lp = _sp_logit_beta_logpdf(η[1], smc2.p_edge_prior[1], smc2.p_edge_prior[2])
    if smc2.fixed_rec === nothing
        lp += _sp_logit_beta_logpdf(η[2], smc2.p_rec_prior[1], smc2.p_rec_prior[2])
    end
    return lp
end

function OnlineSMC2Surveillance(A::AbstractMatrix{<:Real},
                                founders::AbstractVector{<:Integer};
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
    Af = _sp_validate_prob_matrix(A)
    N = size(Af, 1)
    fvec = Int.(collect(founders))
    for f in fvec; (1 <= f <= N) || throw(BoundsError(1:N, f)); end
    Nθ = Int(n_theta); Mx = Int(n_state)
    (Nθ >= 2 && Mx >= 1) || throw(ArgumentError("Require n_theta >= 2 and n_state >= 1."))
    τθ = Float64(ess_theta_threshold); τx = Float64(ess_state_threshold)
    (isfinite(τθ) && 0.0 <= τθ <= 1.0 && isfinite(τx) && 0.0 <= τx <= 1.0) ||
        throw(ArgumentError("ESS thresholds must lie in [0, 1]."))
    rsteps = Int(rejuvenate_steps)
    rsteps >= 0 || throw(ArgumentError("rejuvenate_steps must be >= 0."))

    αe, βe = Float64(p_edge_prior[1]), Float64(p_edge_prior[2])
    (isfinite(αe) && isfinite(βe) && αe > 0.0 && βe > 0.0) ||
        throw(ArgumentError("p_edge_prior requires α > 0, β > 0."))
    αr, βr = Float64(p_rec_prior[1]), Float64(p_rec_prior[2])
    (isfinite(αr) && isfinite(βr) && αr > 0.0 && βr > 0.0) ||
        throw(ArgumentError("p_rec_prior requires α > 0, β > 0."))

    frec = if fixed_rec === nothing
        nothing
    elseif fixed_rec isa Real
        _sp_validate_rec_probs(fill(Float64(fixed_rec), N), N)
    else
        _sp_validate_rec_probs(fixed_rec, N)
    end
    d = frec === nothing ? 2 : 1

    rej_sd = if rejuvenate_proposal_sd === nothing
        nothing
    elseif rejuvenate_proposal_sd isa Real
        s = Float64(rejuvenate_proposal_sd)
        (isfinite(s) && s > 0.0) || throw(ArgumentError("rejuvenate_proposal_sd must be finite and > 0."))
        fill(s, d)
    else
        sv = Float64.(collect(rejuvenate_proposal_sd))
        (length(sv) == d && all(x -> isfinite(x) && x > 0.0, sv)) ||
            throw(ArgumentError("rejuvenate_proposal_sd vector must have length $d with entries > 0."))
        sv
    end

    # Validate and snapshot initial prior matrix so caller mutations cannot corrupt replays
    prior_snap = if prior === nothing
        nothing
    else
        s0, a0, r0 = _sp_build_prior(N, fvec, prior)
        hcat(s0, a0, r0)
    end

    rng = MersenneTwister(seed)
    thetas = Matrix{Float64}(undef, d, Nθ)
    inners = Vector{OnlineRBPFSurveillance}(undef, Nθ)
    for j in 1:Nθ
        ηe = _sp_rand_logit_beta(rng, αe, βe)
        pe = _sp_sigmoid(ηe)
        thetas[1, j] = ηe
        if frec === nothing
            ηr = _sp_rand_logit_beta(rng, αr, βr)
            pr = _sp_sigmoid(ηr)
            thetas[2, j] = ηr
            rec_j = fill(pr, N)
        else
            rec_j = frec
        end
        inners[j] = OnlineRBPFSurveillance(pe .* Af, rec_j, fvec;
                                           n_particles = Mx, ess_threshold = τx,
                                           prior = prior_snap)
    end

    log_w = fill(-log(Float64(Nθ)), Nθ)
    w = fill(1.0 / Nθ, Nθ)
    batch_history = [Tuple{Vector{IndividualTestObs}, Vector{Int}}[]]
    return OnlineSMC2Surveillance(N, Af, fvec, prior_snap, frec, (αe, βe), (αr, βr),
                                  Nθ, Mx, τθ, τx, rsteps, rej_sd, thetas, log_w, w,
                                  inners, falses(N), 0, batch_history,
                                  0.0, 0, 0, 0, 0, nothing)
end

function Base.show(io::IO, smc2::OnlineSMC2Surveillance)
    print(io, "OnlineSMC2Surveillance(N=", smc2.N, ", n_theta=", smc2.n_theta,
          ", n_state=", smc2.n_state, ", step=", smc2.step,
          ", log_evidence=", round(smc2.log_evidence; digits = 4), ")")
end

"""
    step_predict!(smc2::OnlineSMC2Surveillance, rng::AbstractRNG = Random.default_rng()) -> OnlineSMC2Surveillance

Advance all outer parameter particles' inner RBPF state filters by one discrete
step under the current isolation mask.
"""
function step_predict!(smc2::OnlineSMC2Surveillance,
                       rng::AbstractRNG = Random.default_rng())::OnlineSMC2Surveillance
    smc2.step += 1
    push!(smc2.batch_history, Tuple{Vector{IndividualTestObs}, Vector{Int}}[])
    if smc2.collapsed_at !== nothing
        # Keep inner step counters aligned with outer clock even after collapse
        for j in 1:smc2.n_theta
            smc2.inners[j].step = smc2.step
        end
        return smc2
    end
    for j in 1:smc2.n_theta
        step_predict!(smc2.inners[j], rng)
    end
    return smc2
end

"""
    assimilate_tests!(smc2::OnlineSMC2Surveillance,
                      observations::AbstractVector{IndividualTestObs},
                      rng::AbstractRNG = Random.default_rng();
                      isolate_nodes = Int[]) -> NamedTuple

Assimilate step-`smc2.step` diagnostic tests across all outer parameter
particles, update outer log-weights via each inner RBPF's `step_log_evidence`,
and perform exact SMC² resample-and-PMMH-rejuvenation when outer
`ESS < ess_theta_threshold * n_theta`.

Returns `(step_log_evidence, ess_theta, resampled, rejuvenated, collapsed)`,
where `ess_theta` is the pre-resampling outer effective sample size.
"""
function assimilate_tests!(smc2::OnlineSMC2Surveillance,
                           observations::AbstractVector{IndividualTestObs},
                           rng::AbstractRNG = Random.default_rng();
                           isolate_nodes::AbstractVector{<:Integer} = Int[])
    for o in observations
        (1 <= o.node <= smc2.N) || throw(BoundsError(1:smc2.N, o.node))
        o.step == smc2.step ||
            throw(ArgumentError("Observation step $(o.step) does not match SMC² step $(smc2.step)."))
    end
    iso_idxs = Int[Int(nd) for nd in isolate_nodes]
    for i in iso_idxs
        (1 <= i <= smc2.N) || throw(BoundsError(1:smc2.N, i))
    end

    # Record exact ordered batch for faithful PMMH rejuvenation replay
    push!(smc2.batch_history[smc2.step + 1], (IndividualTestObs[o for o in observations], copy(iso_idxs)))

    if smc2.collapsed_at !== nothing
        for i in iso_idxs; smc2.isolated[i] = true; end
        for j in 1:smc2.n_theta
            !isempty(iso_idxs) && isolate_nodes!(smc2.inners[j], iso_idxs)
        end
        return (step_log_evidence = NaN, ess_theta = 0.0,
                resampled = false, rejuvenated = false, collapsed = true)
    end

    Nθ = smc2.n_theta
    step_le = 0.0
    if !isempty(observations)
        for j in 1:Nθ
            if !isfinite(smc2.log_w[j])
                !isempty(iso_idxs) && isolate_nodes!(smc2.inners[j], iso_idxs)
                continue
            end
            rj = assimilate_tests!(smc2.inners[j], observations, rng; isolate_nodes = iso_idxs)
            if rj.collapsed || !isfinite(rj.step_log_evidence)
                smc2.log_w[j] = -Inf
            else
                smc2.log_w[j] += rj.step_log_evidence
            end
        end

        lse = _sp_logsumexp(smc2.log_w)
        if !isfinite(lse)
            smc2.collapsed_at = smc2.step
            smc2.log_evidence = -Inf
            fill!(smc2.w, 0.0)
            for i in iso_idxs; smc2.isolated[i] = true; end
            return (step_log_evidence = -Inf, ess_theta = 0.0,
                    resampled = false, rejuvenated = false, collapsed = true)
        end
        step_le = lse
        smc2.log_evidence += lse
        @inbounds for j in 1:Nθ
            smc2.log_w[j] -= lse
            smc2.w[j] = exp(smc2.log_w[j])
        end
    else
        for j in 1:Nθ
            !isempty(iso_idxs) && isolate_nodes!(smc2.inners[j], iso_idxs)
        end
    end

    for i in iso_idxs; smc2.isolated[i] = true; end

    sum_w2 = 0.0
    @inbounds for j in 1:Nθ
        sum_w2 += smc2.w[j] * smc2.w[j]
    end
    ess_θ = sum_w2 > 0.0 ? min(Float64(Nθ), 1.0 / sum_w2) : 0.0

    resampled = false
    rejuvenated = false
    if ess_θ < smc2.ess_theta_threshold * Nθ - 1e-12 * Nθ && ess_θ > 0.0
        # 1. Systematic resampling of outer (theta, inner_filter) particles
        anc = _sp_systematic_resample(smc2.w, rng)
        new_thetas = similar(smc2.thetas)
        new_inners = Vector{OnlineRBPFSurveillance}(undef, Nθ)
        for j in 1:Nθ
            a = anc[j]
            new_thetas[:, j] .= @view smc2.thetas[:, a]
            new_inners[j] = _sp_clone_online_filter(smc2.inners[a])
        end
        smc2.thetas = new_thetas
        smc2.inners = new_inners
        fill!(smc2.log_w, -log(Float64(Nθ)))
        fill!(smc2.w, 1.0 / Nθ)
        resampled = true
        smc2.resample_count += 1

        # 2. Exact PMMH rejuvenation moves on resampled outer particles:
        #    When rejuvenate_proposal_sd === nothing, compute a sequential
        #    leave-one-out empirical SD from the other Nθ - 1 particles so the
        #    proposal scale for particle j is strictly independent of θ_j!
        if smc2.rejuvenate_steps > 0
            rejuvenated = true
            smc2.rejuvenation_count += 1
            d = size(smc2.thetas, 1)
            prop_sd = Vector{Float64}(undef, d)
            η_prop = Vector{Float64}(undef, d)
            scale_d = 2.38 / sqrt(Float64(d))

            for _ in 1:smc2.rejuvenate_steps
                for j in 1:Nθ
                    if smc2.rejuvenate_proposal_sd !== nothing
                        copyto!(prop_sd, smc2.rejuvenate_proposal_sd)
                    elseif Nθ <= 2
                        fill!(prop_sd, 0.5)
                    else
                        # Leave-one-out mean & variance over m != j (independent of θ_j)
                        n_other = Nθ - 1
                        for k in 1:d
                            s1 = 0.0
                            @inbounds for m in 1:Nθ
                                m == j && continue
                                s1 += smc2.thetas[k, m]
                            end
                            μk = s1 / n_other
                            s2 = 0.0
                            @inbounds for m in 1:Nθ
                                m == j && continue
                                dv = smc2.thetas[k, m] - μk
                                s2 += dv * dv
                            end
                            vk = s2 / max(1, n_other - 1)
                            prop_sd[k] = max(0.15, scale_d * sqrt(vk + 1e-4))
                        end
                    end

                    η_cur = @view smc2.thetas[:, j]
                    lp_cur = _sp_smc2_log_prior(smc2, η_cur)
                    ll_cur = smc2.inners[j].log_evidence
                    for k in 1:d
                        η_prop[k] = η_cur[k] + prop_sd[k] * randn(rng)
                    end
                    lp_prop = _sp_smc2_log_prior(smc2, η_prop)
                    smc2.rejuvenation_proposals += 1
                    isfinite(lp_prop) || continue
                    P_p, rec_p = _sp_smc2_theta_to_model(smc2, η_prop)
                    inner_p = _sp_replay_online_filter(P_p, rec_p, smc2.founders, smc2.prior,
                                                       smc2.n_state, smc2.ess_state_threshold,
                                                       smc2.batch_history, smc2.step, rng)
                    ll_prop = inner_p.log_evidence
                    if isfinite(ll_prop)
                        log_alpha = (lp_prop + ll_prop) - (lp_cur + ll_cur)
                        if log_alpha >= 0.0 || log(rand(rng)) < log_alpha
                            smc2.thetas[:, j] .= η_prop
                            smc2.inners[j] = inner_p
                            smc2.rejuvenation_accepts += 1
                        end
                    end
                end
            end
        end
    end

    return (step_log_evidence = step_le, ess_theta = ess_θ,
            resampled = resampled, rejuvenated = rejuvenated, collapsed = false)
end

"""
    smc2_parameter_posterior(smc2::OnlineSMC2Surveillance) -> NamedTuple

Return weighted posterior summaries on the natural probability scale
`(param_names, mean, sd, ess_theta, particles, weights)`.
"""
function smc2_parameter_posterior(smc2::OnlineSMC2Surveillance)
    d = size(smc2.thetas, 1)
    Nθ = smc2.n_theta
    pnames = d == 1 ? [:p_edge] : [:p_edge, :p_rec]
    if smc2.collapsed_at !== nothing
        return (param_names = pnames, mean = fill(NaN, d), sd = fill(NaN, d),
                ess_theta = 0.0, particles = fill(NaN, Nθ, d), weights = zeros(Float64, Nθ))
    end
    pts = Matrix{Float64}(undef, Nθ, d)
    @inbounds for j in 1:Nθ, k in 1:d
        pts[j, k] = _sp_sigmoid(smc2.thetas[k, j])
    end
    w = smc2.w
    μ = Float64[sum(w[j] * pts[j, k] for j in 1:Nθ) for k in 1:d]
    sd = Float64[sqrt(max(0.0, sum(w[j] * (pts[j, k] - μ[k])^2 for j in 1:Nθ))) for k in 1:d]
    sum_w2 = sum(wj * wj for wj in w)
    ess = sum_w2 > 0.0 ? min(Float64(Nθ), 1.0 / sum_w2) : 0.0
    return (param_names = pnames, mean = μ, sd = sd, ess_theta = ess,
            particles = pts, weights = copy(w))
end

"""
    posterior_marginals(smc2::OnlineSMC2Surveillance) -> NamedTuple

Return node state marginals `(S, I, R)` integrated over BOTH parameter
uncertainty (`w`) and inner state particles.
"""
function posterior_marginals(smc2::OnlineSMC2Surveillance)
    N = smc2.N
    if smc2.collapsed_at !== nothing
        return (S = fill(NaN, N), I = fill(NaN, N), R = fill(NaN, N))
    end
    S = zeros(Float64, N); I = zeros(Float64, N); R = zeros(Float64, N)
    for j in 1:smc2.n_theta
        wj = smc2.w[j]
        wj == 0.0 && continue
        mj = posterior_marginals(smc2.inners[j])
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

"""
    node_risk_scores(smc2::OnlineSMC2Surveillance; sensitivity = 0.9,
                     specificity = 0.99, target = :I) -> NamedTuple

Compute per-node active-surveillance acquisition scores integrated over BOTH
parameter uncertainty `θ` and latent epidemic state `X`:
- `S, I, R`: marginal posterior state probabilities
- `entropy`: total state entropy `H(X_i | y_{0:t})` (nats)
- `info_gain`: exact 1-step binary-test mutual information `I(X_i; Y_i | y_{0:t})` (nats)
- `param_info_gain`: particle-cloud BALD mutual information estimate
  `Î(θ; Y_i | y_{0:t}) = h_2(q̄_i) - ∑_g W_g h_2(q̄_{i,g})` (nats), grouping
  duplicate outer parameter values `g` so identical parameters yield exact zero
  parameter information gain. Note: for distinct parameters with finite
  `n_state`, concavity of `h_2` introduces a small upward nested-Monte-Carlo
  bias that vanishes as `n_state -> ∞`.
- `downstream_risk`: exact parameter- and state-averaged expected immediate
  onward infections prevented by isolating node `i`
"""
function node_risk_scores(smc2::OnlineSMC2Surveillance;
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
    if smc2.collapsed_at !== nothing
        nanv = fill(NaN, N)
        return (S = copy(nanv), I = copy(nanv), R = copy(nanv),
                entropy = copy(nanv), info_gain = copy(nanv),
                param_info_gain = copy(nanv), downstream_risk = copy(nanv))
    end

    S = zeros(Float64, N); I = zeros(Float64, N); R = zeros(Float64, N)
    dr = zeros(Float64, N)
    d_th = size(smc2.thetas, 1)

    # Group duplicate outer parameter values before computing conditional entropy
    # so identical-parameter clones contribute zero within-parameter noise to BALD.
    grp_id = Dict{Vector{Float64}, Int}()
    grp_w  = Float64[]
    grp_wq = Vector{Vector{Float64}}()

    for j in 1:smc2.n_theta
        wj = smc2.w[j]
        wj == 0.0 && continue
        scj = node_risk_scores(smc2.inners[j];
                               sensitivity = se, specificity = sp, target = target)
        key = Float64[smc2.thetas[k, j] for k in 1:d_th]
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

"""
    select_next_tests(smc2::OnlineSMC2Surveillance, budget::Integer;
                      policy = :max_param_info_gain, sensitivity = 0.9,
                      specificity = 0.99, target = :I,
                      eligible = nothing, exclude_isolated = true,
                      rng = Random.default_rng()) -> Vector{Int}

Select up to `budget` distinct nodes to test next under parameter-and-state
uncertainty from `OnlineSMC2Surveillance`. Supports all policies of
`select_next_tests(::OnlineRBPFSurveillance, ...)` PLUS `:max_param_info_gain`
(BALD marginal-ranking heuristic selecting nodes with largest individual
`Î(θ; Y_i | y_{0:t})`; exact for `budget == 1` under the particle approximation).
"""
function select_next_tests(smc2::OnlineSMC2Surveillance,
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

    if policy === :random || smc2.collapsed_at !== nothing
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
