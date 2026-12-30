# ===========================================================================
# Individual State-Probability Solvers, Cutset Rao–Blackwellized Message
# Passing, and Exact Rao–Blackwellized Particle Filtering
# (Sharkey 2008; Karrer–Newman 2010; Wilkinson–Sharkey 2014; ForwardSIR)
# ===========================================================================

# ---------------------------------------------------------------------------
# Internal validation, sparse adjacency & exact small-network helpers
# ---------------------------------------------------------------------------

function _sp_validate_prob_matrix(P::AbstractMatrix{<:Real})::Matrix{Float64}
    N = size(P, 1)
    (N >= 1 && size(P, 2) == N) ||
        throw(ArgumentError("Transmission probability matrix P must be non-empty and square; got $(size(P))."))
    Pf = Float64.(P)
    @inbounds for i in 1:N, j in 1:N
        v = Pf[i, j]
        (isfinite(v) && 0.0 <= v <= 1.0) ||
            throw(ArgumentError("P[$i, $j] = $v must be finite and in [0, 1]."))
        if i == j && v != 0.0
            throw(ArgumentError("Self-transmission P[$i, $i] = $v must be 0."))
        end
    end
    return Pf
end

function _sp_validate_rate_matrix(W::AbstractMatrix{<:Real})::Matrix{Float64}
    N = size(W, 1)
    (N >= 1 && size(W, 2) == N) ||
        throw(ArgumentError("Transmission rate matrix W must be non-empty and square; got $(size(W))."))
    Wf = Float64.(W)
    @inbounds for i in 1:N, j in 1:N
        v = Wf[i, j]
        (isfinite(v) && v >= 0.0) ||
            throw(ArgumentError("W[$i, $j] = $v must be finite and >= 0."))
        if i == j && v != 0.0
            throw(ArgumentError("Self-transmission rate W[$i, $i] = $v must be 0."))
        end
    end
    return Wf
end

function _sp_validate_rec_probs(rec::AbstractVector{<:Real}, N::Int)::Vector{Float64}
    length(rec) == N ||
        throw(ArgumentError("Recovery probability vector rec has length $(length(rec)) != N = $N."))
    rf = Float64.(rec)
    @inbounds for i in 1:N
        v = rf[i]
        (isfinite(v) && 0.0 <= v <= 1.0) ||
            throw(ArgumentError("rec[$i] = $v must be finite and in [0, 1]."))
    end
    return rf
end

function _sp_validate_rec_rates(γ::AbstractVector{<:Real}, N::Int)::Vector{Float64}
    length(γ) == N ||
        throw(ArgumentError("Recovery rate vector γ has length $(length(γ)) != N = $N."))
    gf = Float64.(γ)
    @inbounds for i in 1:N
        v = gf[i]
        (isfinite(v) && v >= 0.0) ||
            throw(ArgumentError("γ[$i] = $v must be finite and >= 0."))
    end
    return gf
end

function _sp_build_prior(N::Int, founders, prior)
    if prior !== nothing
        size(prior) == (N, 3) ||
            throw(ArgumentError("prior must be an (N, 3) matrix with columns (S, I, R); got $(size(prior))."))
        s0 = Vector{Float64}(undef, N)
        a0 = Vector{Float64}(undef, N)
        r0 = Vector{Float64}(undef, N)
        @inbounds for i in 1:N
            si = Float64(prior[i, 1])
            ai = Float64(prior[i, 2])
            ri = Float64(prior[i, 3])
            (isfinite(si) && isfinite(ai) && isfinite(ri) &&
             si >= 0.0 && ai >= 0.0 && ri >= 0.0) ||
                throw(ArgumentError("prior row $i must contain finite non-negative probabilities."))
            tot = si + ai + ri
            abs(tot - 1.0) <= 1e-9 ||
                throw(ArgumentError("prior row $i sums to $tot; expected 1.0."))
            s0[i] = si / tot
            a0[i] = ai / tot
            r0[i] = ri / tot
        end
        return (s0, a0, r0)
    end
    s0 = ones(Float64, N)
    a0 = zeros(Float64, N)
    r0 = zeros(Float64, N)
    for f in founders
        fi = Int(f)
        (1 <= fi <= N) || throw(BoundsError(1:N, fi))
        s0[fi] = 0.0
        a0[fi] = 1.0
        r0[fi] = 0.0
    end
    return (s0, a0, r0)
end

function _sp_sparse_adj(M::Matrix{Float64})
    N = size(M, 1)
    out_nbrs = [Int[] for _ in 1:N]
    out_vals = [Float64[] for _ in 1:N]
    in_nbrs  = [Int[] for _ in 1:N]
    in_vals  = [Float64[] for _ in 1:N]
    @inbounds for j in 1:N
        for i in 1:N
            v = M[i, j]
            if v > 0.0
                push!(out_nbrs[j], i)
                push!(out_vals[j], v)
                push!(in_nbrs[i], j)
                push!(in_vals[i], v)
            end
        end
    end
    return (out_nbrs = out_nbrs, out_vals = out_vals,
            in_nbrs = in_nbrs, in_vals = in_vals)
end

@inline function _sp_logsumexp(v::AbstractVector{Float64})::Float64
    isempty(v) && return -Inf
    m = maximum(v)
    isfinite(m) || return m
    s = 0.0
    @inbounds for x in v
        s += exp(x - m)
    end
    return m + log(s)
end

@inline function _sp_normalize_triple(s::Float64, a::Float64, r::Float64)
    sc = s > 0.0 ? s : 0.0
    ac = a > 0.0 ? a : 0.0
    rc = r > 0.0 ? r : 0.0
    tot = sc + ac + rc
    if tot > 0.0
        inv_t = 1.0 / tot
        return (sc * inv_t, ac * inv_t, rc * inv_t)
    end
    return (0.0, 0.0, 1.0)
end

@inline function _sp_log1m(p::Float64)::Float64
    return p >= 1.0 ? -Inf : log1p(-p)
end

@inline function _sp_one_minus_exp(ls::Float64)::Float64
    return ls == -Inf ? 1.0 : -expm1(ls)
end

function _sp_checked_pow3(N::Int, max_states::Int, fname::String)::Int
    max_states >= 1 || throw(ArgumentError("$fname requires max_states >= 1; got $max_states."))
    n_states = 1
    for _ in 1:N
        n_states > max_states ÷ 3 && throw(ArgumentError(
            "$fname requires 3^$N > max_states = $max_states."))
        n_states *= 3
    end
    return n_states
end

function _sp_systematic_resample(w::Vector{Float64}, rng::AbstractRNG)::Vector{Int}
    M = length(w)
    idx = Vector{Int}(undef, M)
    last_pos = findlast(>(0.0), w)
    last_pos === nothing && throw(ArgumentError("Cannot resample from all-zero weights."))
    u0 = rand(rng) / M
    cdf = 0.0
    j = 0
    @inbounds for m in 1:M
        u = u0 + (m - 1) / M
        while j < last_pos && cdf <= u
            j += 1
            cdf += w[j]
        end
        idx[m] = j
    end
    return idx
end

# ---------------------------------------------------------------------------
# Exact 3^N Brute-Force Discrete Oracles (for verification on small graphs)
# ---------------------------------------------------------------------------

function _sp_decode_state!(x::Vector{Int8}, idx::Int, N::Int)
    v = idx - 1
    @inbounds for i in 1:N
        x[i] = Int8(v % 3)
        v ÷= 3
    end
    return x
end

function _sp_exact_discrete_step!(p_next::Vector{Float64}, p_cur::Vector{Float64},
                                  in_nbrs::Vector{Vector{Int}}, in_vals::Vector{Vector{Float64}},
                                  rec::Vector{Float64}, pow3::Vector{Int}, N::Int)
    fill!(p_next, 0.0)
    x = Vector{Int8}(undef, N)
    p_stay = Vector{Float64}(undef, N)
    p_move = Vector{Float64}(undef, N)
    branch_nodes = Int[]
    sizehint!(branch_nodes, N)

    @inbounds for idx in eachindex(p_cur)
        prob = p_cur[idx]
        prob == 0.0 && continue
        _sp_decode_state!(x, idx, N)
        empty!(branch_nodes)
        base_idx = 1
        base_prob = prob
        for i in 1:N
            xi = x[i]
            if xi == 0
                q = 1.0
                nbrs = in_nbrs[i]
                vals = in_vals[i]
                for k in eachindex(nbrs)
                    if x[nbrs[k]] == 1
                        q *= (1.0 - vals[k])
                    end
                end
                if q == 1.0
                    # stays S (0)
                elseif q == 0.0
                    base_idx += pow3[i]
                else
                    p_stay[i] = q
                    p_move[i] = 1.0 - q
                    push!(branch_nodes, i)
                end
            elseif xi == 1
                gi = rec[i]
                if gi == 0.0
                    base_idx += pow3[i]
                elseif gi == 1.0
                    base_idx += 2 * pow3[i]
                else
                    base_idx += pow3[i]
                    p_stay[i] = 1.0 - gi
                    p_move[i] = gi
                    push!(branch_nodes, i)
                end
            else
                base_idx += 2 * pow3[i]
            end
        end

        nb = length(branch_nodes)
        if nb == 0
            p_next[base_idx] += base_prob
        else
            n_mask = 1 << nb
            for mask in 0:(n_mask - 1)
                w = base_prob
                t_idx = base_idx
                for b in 1:nb
                    node = branch_nodes[b]
                    if ((mask >> (b - 1)) & 1) == 1
                        w *= p_move[node]
                        t_idx += pow3[node]
                    else
                        w *= p_stay[node]
                    end
                end
                p_next[t_idx] += w
            end
        end
    end
    return p_next
end

function _sp_marginalize_joint!(S::Matrix{Float64}, I::Matrix{Float64}, R::Matrix{Float64},
                                row::Int, p::Vector{Float64}, N::Int)
    x = Vector{Int8}(undef, N)
    @inbounds for i in 1:N
        S[row, i] = 0.0
        I[row, i] = 0.0
        R[row, i] = 0.0
    end
    @inbounds for idx in eachindex(p)
        prob = p[idx]
        prob == 0.0 && continue
        _sp_decode_state!(x, idx, N)
        for i in 1:N
            xi = x[i]
            if xi == 0
                S[row, i] += prob
            elseif xi == 1
                I[row, i] += prob
            else
                R[row, i] += prob
            end
        end
    end
    return nothing
end

"""
    exact_discrete_sir_states(P, rec, founders, K; prior = nothing, max_states = 20_000)

Exact brute-force `3^N` Markov chain propagator for synchronous discrete-time
network SIR where `P[i, j]` is the per-step transmission probability from
infected node `j` to susceptible node `i` and `rec[j]` is node `j`'s per-step
recovery probability. Returns `(steps, S, I, R)` with `(K + 1) × N` marginal
probability matrices.
"""
function exact_discrete_sir_states(P::AbstractMatrix{<:Real},
                                   rec::AbstractVector{<:Real},
                                   founders::AbstractVector{<:Integer},
                                   K::Integer;
                                   prior = nothing,
                                   max_states::Int = 20_000)
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    n_states = _sp_checked_pow3(N, max_states, "exact_discrete_sir_states")

    s0, a0, r0 = _sp_build_prior(N, founders, prior)
    adj = _sp_sparse_adj(Pf)
    pow3 = [3^(i - 1) for i in 1:N]

    p_cur = Vector{Float64}(undef, n_states)
    p_nxt = zeros(Float64, n_states)
    x = Vector{Int8}(undef, N)
    @inbounds for idx in 1:n_states
        _sp_decode_state!(x, idx, N)
        w = 1.0
        for i in 1:N
            xi = x[i]
            w *= (xi == 0 ? s0[i] : (xi == 1 ? a0[i] : r0[i]))
            w == 0.0 && break
        end
        p_cur[idx] = w
    end

    S = zeros(Float64, Ki + 1, N)
    I = zeros(Float64, Ki + 1, N)
    R = zeros(Float64, Ki + 1, N)
    _sp_marginalize_joint!(S, I, R, 1, p_cur, N)

    for k in 1:Ki
        _sp_exact_discrete_step!(p_nxt, p_cur, adj.in_nbrs, adj.in_vals, rf, pow3, N)
        p_cur, p_nxt = p_nxt, p_cur
        _sp_marginalize_joint!(S, I, R, k + 1, p_cur, N)
    end

    return (steps = collect(0:Ki), S = S, I = I, R = R)
end

# ---------------------------------------------------------------------------
# Prototype 1: Sharkey (2008) Individual-Level Node & Pair-Closure Solvers
#              + Discrete DMP + Cycle-Closure Bias Audit
# ---------------------------------------------------------------------------

"""
    SharkeySolution

Result container for deterministic individual-level SIR state-probability
solvers (node closure, Sharkey 2008 pair closure, and discrete DMP):
- `times::Vector{Float64}`: evaluation times (continuous or integer steps)
- `S::Matrix{Float64}`, `I::Matrix{Float64}`, `R::Matrix{Float64}`: `(length(times) × N)` matrices
- `closure::Symbol`: `:node_ode`, `:pair_ode`, `:pair_triangle_ode`, `:discrete_node`, or `:discrete_dmp`
- `valid_simplex::Bool`: `true` iff all saved entries lie in `[-1e-12, 1 + 1e-12]` and row triples sum to `1` within `1e-9` (note: approximate Kirkwood triangle closure can violate probability-simplex bounds on some cyclic/asymmetric graphs).
"""
struct SharkeySolution
    times::Vector{Float64}
    S::Matrix{Float64}
    I::Matrix{Float64}
    R::Matrix{Float64}
    closure::Symbol
    valid_simplex::Bool
end

function _sp_check_simplex(S::Matrix{Float64}, I::Matrix{Float64}, R::Matrix{Float64})::Bool
    @inbounds for idx in eachindex(S)
        s = S[idx]; a = I[idx]; r = R[idx]
        (isfinite(s) && isfinite(a) && isfinite(r) &&
         s >= -1e-12 && s <= 1.0 + 1e-12 &&
         a >= -1e-12 && a <= 1.0 + 1e-12 &&
         r >= -1e-12 && r <= 1.0 + 1e-12 &&
         abs((s + a + r) - 1.0) <= 1e-9) || return false
    end
    return true
end

function SharkeySolution(times::Vector{Float64}, S::Matrix{Float64},
                         I::Matrix{Float64}, R::Matrix{Float64},
                         closure::Symbol)
    return SharkeySolution(times, S, I, R, closure, _sp_check_simplex(S, I, R))
end

function Base.show(io::IO, sol::SharkeySolution)
    print(io, "SharkeySolution(closure=:", sol.closure,
          ", n_nodes=", size(sol.S, 2), ", n_times=", length(sol.times),
          ", valid_simplex=", sol.valid_simplex, ")")
end

function _sp_resolve_timegrid(tspan::Tuple{Real, Real}, dt::Real, saveat)
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    (isfinite(t0) && isfinite(t1) && t1 >= t0) ||
        throw(ArgumentError("tspan must be finite with t1 >= t0; got $tspan."))
    dtf = Float64(dt)
    (isfinite(dtf) && dtf > 0.0) ||
        throw(ArgumentError("dt must be finite and > 0; got $dt."))
    if saveat === nothing
        if t1 == t0
            return (Float64[t0], dtf)
        end
        n_steps = max(1, round(Int, (t1 - t0) / dtf))
        ts = collect(range(t0, t1; length = n_steps + 1))
        return (ts, dtf)
    end
    ts = Float64.(collect(saveat))
    (!isempty(ts) && all(isfinite, ts) && issorted(ts) && ts[1] >= t0 && ts[end] <= t1) ||
        throw(ArgumentError("saveat must be non-empty, sorted, finite, and inside tspan."))
    return (ts, dtf)
end

"""
    sharkey_node_ode(W, γ, founders, tspan; dt = 0.01, saveat = nothing, prior = nothing) -> SharkeySolution

Sharkey (2008) first-order individual-level node closure (N-intertwined mean-field
approximation / NIMFA) for continuous-time network SIR:

```text
dS_i/dt = -S_i ∑_{j ≠ i} W[i, j] I_j,
dI_i/dt =  S_i ∑_{j ≠ i} W[i, j] I_j - γ_i I_i,
dR_i/dt =  γ_i I_i.
```

Integrated with RK4 and automatic substepping so `h_sub * max_rate <= 0.25`.
"""
function sharkey_node_ode(W::AbstractMatrix{<:Real},
                          γ::AbstractVector{<:Real},
                          founders::AbstractVector{<:Integer},
                          tspan::Tuple{Real, Real};
                          dt::Real = 0.01,
                          saveat = nothing,
                          prior = nothing)::SharkeySolution
    Wf = _sp_validate_rate_matrix(W)
    N = size(Wf, 1)
    γf = _sp_validate_rec_rates(γ, N)
    s0, a0, r0 = _sp_build_prior(N, founders, prior)
    ts, dt_max = _sp_resolve_timegrid(tspan, dt, saveat)
    adj = _sp_sparse_adj(Wf)

    # State layout: y[1:N] = S, y[N+1:2N] = I, y[2N+1:3N] = R
    y = vcat(s0, a0, r0)
    n_t = length(ts)
    S_out = Matrix{Float64}(undef, n_t, N)
    I_out = Matrix{Float64}(undef, n_t, N)
    R_out = Matrix{Float64}(undef, n_t, N)

    max_rate = 0.0
    for i in 1:N
        ri = γf[i] + sum(adj.in_vals[i]; init = 0.0)
        ri > max_rate && (max_rate = ri)
    end

    function rhs!(dy::Vector{Float64}, yv::Vector{Float64})
        @inbounds for i in 1:N
            si = yv[i]
            ai = yv[N + i]
            foi = 0.0
            nbrs = adj.in_nbrs[i]
            vals = adj.in_vals[i]
            for k in eachindex(nbrs)
                foi += vals[k] * yv[N + nbrs[k]]
            end
            inf_flux = si * foi
            rec_flux = γf[i] * ai
            dy[i] = -inf_flux
            dy[N + i] = inf_flux - rec_flux
            dy[2N + i] = rec_flux
        end
        return dy
    end

    k1 = similar(y); k2 = similar(y); k3 = similar(y); k4 = similar(y); yt = similar(y)
    t_cur = Float64(tspan[1])

    for (ti, t_target) in enumerate(ts)
        rem = t_target - t_cur
        if rem > 0.0
            h_lim = max_rate > 0.0 ? min(dt_max, 0.25 / max_rate) : dt_max
            n_sub = max(1, ceil(Int, rem / h_lim))
            h = rem / n_sub
            for _ in 1:n_sub
                rhs!(k1, y)
                @inbounds for idx in eachindex(y); yt[idx] = y[idx] + 0.5 * h * k1[idx]; end
                rhs!(k2, yt)
                @inbounds for idx in eachindex(y); yt[idx] = y[idx] + 0.5 * h * k2[idx]; end
                rhs!(k3, yt)
                @inbounds for idx in eachindex(y); yt[idx] = y[idx] + h * k3[idx]; end
                rhs!(k4, yt)
                @inbounds for idx in eachindex(y)
                    y[idx] += (h / 6.0) * (k1[idx] + 2.0 * k2[idx] + 2.0 * k3[idx] + k4[idx])
                end
            end
            t_cur = t_target
        end
        @inbounds for i in 1:N
            S_out[ti, i] = y[i]
            I_out[ti, i] = y[N + i]
            R_out[ti, i] = y[2N + i]
        end
    end

    return SharkeySolution(ts, S_out, I_out, R_out, :node_ode)
end

@inline function _sp_tree_triple(p_ab::Float64, p_bc::Float64, p_b::Float64)::Float64
    (p_b <= 0.0 || p_ab <= 0.0 || p_bc <= 0.0) && return 0.0
    val = (p_ab / p_b) * p_bc
    ub = min(p_ab, p_bc)
    return val > ub ? ub : val
end

@inline function _sp_kirkwood_triple(p_ab::Float64, p_bc::Float64, p_ac::Float64,
                                     p_a::Float64, p_b::Float64, p_c::Float64)::Float64
    (p_a <= 0.0 || p_b <= 0.0 || p_c <= 0.0 ||
     p_ab <= 0.0 || p_bc <= 0.0 || p_ac <= 0.0) && return 0.0
    val = (p_ab / p_a) * (p_bc / p_b) * (p_ac / p_c)
    ub = min(p_ab, min(p_bc, p_ac))
    return val > ub ? ub : val
end

"""
    sharkey_pair_ode(W, γ, founders, tspan; dt = 0.01, saveat = nothing,
                     prior = nothing, triangle_closure = false) -> SharkeySolution

Sharkey (2008) individual-level pair-closure ODEs (*J. Math. Biol.* 57:311–331)
for continuous-time network SIR (`O(N + |E|)` state variables):
tracks exact single expectations `⟨S_i⟩, ⟨I_i⟩, ⟨R_i⟩` together with unordered-edge
pair expectations `⟨S_i S_j⟩`, directed `⟨S_i I_j⟩, ⟨S_j I_i⟩`, and (when
`triangle_closure = true`) `⟨I_i I_j⟩`.

- With `triangle_closure = false` (default): uses Sharkey's tree triple closure
  `⟨X_i Y_j Z_k⟩ ≈ ⟨X_i Y_j⟩ ⟨Y_j Z_k⟩ / ⟨Y_j⟩`, whose underlying ODE system
  is **mathematically exact** on any undirected tree or polytree (both directed
  and bidirectional edges, integrated numerically via RK4).
- With `triangle_closure = true`: applies the Kirkwood triangle closure
  `⟨X_i Y_j Z_k⟩ ≈ (⟨X_i Y_j⟩ ⟨Y_j Z_k⟩ ⟨X_i Z_k⟩) / (⟨X_i⟩ ⟨Y_j⟩ ⟨Z_k⟩)`
  whenever `{i, k}` is also an undirected edge. Because Kirkwood triple closure
  is a moment approximation that does not enforce global joint realizability,
  it can produce small negative probabilities on some graphs; inspect
  `sol.valid_simplex` to detect simplex violations.
"""
function sharkey_pair_ode(W::AbstractMatrix{<:Real},
                          γ::AbstractVector{<:Real},
                          founders::AbstractVector{<:Integer},
                          tspan::Tuple{Real, Real};
                          dt::Real = 0.01,
                          saveat = nothing,
                          prior = nothing,
                          triangle_closure::Bool = false)::SharkeySolution
    Wf = _sp_validate_rate_matrix(W)
    N = size(Wf, 1)
    γf = _sp_validate_rec_rates(γ, N)
    s0, a0, r0 = _sp_build_prior(N, founders, prior)
    ts, dt_max = _sp_resolve_timegrid(tspan, dt, saveat)
    adj = _sp_sparse_adj(Wf)

    # Index all unordered edges {u, v} with u < v whenever W[u, v] > 0 or W[v, u] > 0
    u_edges = Tuple{Int, Int}[]
    edge_id = Dict{Tuple{Int, Int}, Int}()
    for u in 1:N, v in (u + 1):N
        if Wf[u, v] > 0.0 || Wf[v, u] > 0.0
            push!(u_edges, (u, v))
            edge_id[(u, v)] = length(u_edges)
        end
    end
    E = length(u_edges)

    # Directed pair lookup: (i, j) -> index in state vector for <S_i I_j>
    # Layout:
    #   1:N                  -> <S_i>
    #   N+1:2N               -> <I_i>
    #   2N+1:3N              -> <R_i>
    #   3N + e               -> <S_u S_v>   for e = (u, v), u < v
    #   3N + E + 2e - 1      -> <S_u I_v>
    #   3N + E + 2e          -> <S_v I_u>
    #   3N + 3E + e (if tri) -> <I_u I_v>
    off_SS = 3 * N
    off_SI = 3 * N + E
    off_II = 3 * N + 3 * E
    n_vars = triangle_closure ? (3 * N + 4 * E) : (3 * N + 3 * E)

    @inline function _ss_idx(a::Int, b::Int)::Int
        e = a < b ? get(edge_id, (a, b), 0) : get(edge_id, (b, a), 0)
        return e == 0 ? 0 : (off_SS + e)
    end
    @inline function _si_idx(i::Int, j::Int)::Int
        if i < j
            e = get(edge_id, (i, j), 0)
            return e == 0 ? 0 : (off_SI + 2 * e - 1)
        else
            e = get(edge_id, (j, i), 0)
            return e == 0 ? 0 : (off_SI + 2 * e)
        end
    end
    @inline function _ii_idx(a::Int, b::Int)::Int
        e = a < b ? get(edge_id, (a, b), 0) : get(edge_id, (b, a), 0)
        return e == 0 ? 0 : (off_II + e)
    end

    # Precompile incoming-neighbor index tables for zero-lookup RHS evaluation
    # For each node i, list of (j, W[i, j], si_idx(i, j))
    in_si_idx = [Int[_si_idx(i, j) for j in adj.in_nbrs[i]] for i in 1:N]

    # Precompile triangle closures for each edge e = (u, v)
    # For each ordered pair (i, j) (2E of them):
    #   gain_terms: k in in_nbrs[j], k != i -> (W[j, k], si_idx(j, k), tri_si_ik_idx, k)
    #   loss_terms: k in in_nbrs[i], k != j -> (W[i, k], si_idx(i, k), tri_ii_kj_idx, k)
    gain_terms = [Tuple{Float64, Int, Int, Int}[] for _ in 1:(2 * E)]
    loss_terms = [Tuple{Float64, Int, Int, Int}[] for _ in 1:(2 * E)]
    for e in 1:E
        u, v = u_edges[e]
        for (slot, i, j) in ((2 * e - 1, u, v), (2 * e, v, u))
            gt = gain_terms[slot]
            for (m, k) in enumerate(adj.in_nbrs[j])
                k == i && continue
                w_jk = adj.in_vals[j][m]
                push!(gt, (w_jk, _si_idx(j, k), triangle_closure ? _si_idx(i, k) : 0, k))
            end
            lt = loss_terms[slot]
            for (m, k) in enumerate(adj.in_nbrs[i])
                k == j && continue
                w_ik = adj.in_vals[i][m]
                push!(lt, (w_ik, _si_idx(i, k), triangle_closure ? _ii_idx(k, j) : 0, k))
            end
        end
    end

    # Initialize under independent initial prior
    y = zeros(Float64, n_vars)
    @inbounds for i in 1:N
        y[i] = s0[i]
        y[N + i] = a0[i]
        y[2N + i] = r0[i]
    end
    @inbounds for e in 1:E
        u, v = u_edges[e]
        y[off_SS + e] = s0[u] * s0[v]
        y[off_SI + 2 * e - 1] = s0[u] * a0[v]
        y[off_SI + 2 * e] = s0[v] * a0[u]
        if triangle_closure
            y[off_II + e] = a0[u] * a0[v]
        end
    end

    max_rate = 0.0
    for i in 1:N
        ri = 2.0 * (γf[i] + sum(adj.in_vals[i]; init = 0.0))
        ri > max_rate && (max_rate = ri)
    end

    function rhs!(dy::Vector{Float64}, yv::Vector{Float64})
        # Singles
        @inbounds for i in 1:N
            inf_flux = 0.0
            vals = adj.in_vals[i]
            sidxs = in_si_idx[i]
            for m in eachindex(vals)
                inf_flux += vals[m] * yv[sidxs[m]]
            end
            rec_flux = γf[i] * yv[N + i]
            dy[i] = -inf_flux
            dy[N + i] = inf_flux - rec_flux
            dy[2N + i] = rec_flux
        end

        # Pairs on each unordered edge e = (u, v)
        @inbounds for e in 1:E
            u, v = u_edges[e]
            ss_uv = yv[off_SS + e]
            si_uv = yv[off_SI + 2 * e - 1]
            si_vu = yv[off_SI + 2 * e]
            su = yv[u]; sv = yv[v]

            # Gain into <S_u I_v> (v infected by k != u while u, v are S)
            # also equals loss from <S_u S_v> due to v getting infected
            gain_uv = 0.0
            for (w_vk, idx_sv_ik, tri_su_ik, k) in gain_terms[2 * e - 1]
                p_sv_ik = yv[idx_sv_ik]
                triple = if tri_su_ik > 0
                    _sp_kirkwood_triple(ss_uv, p_sv_ik, yv[tri_su_ik], su, sv, yv[N + k])
                else
                    _sp_tree_triple(ss_uv, p_sv_ik, sv)
                end
                gain_uv += w_vk * triple
            end

            # Gain into <S_v I_u> (u infected by k != v while u, v are S)
            # also equals loss from <S_u S_v> due to u getting infected
            gain_vu = 0.0
            for (w_uk, idx_su_ik, tri_sv_ik, k) in gain_terms[2 * e]
                p_su_ik = yv[idx_su_ik]
                triple = if tri_sv_ik > 0
                    _sp_kirkwood_triple(ss_uv, p_su_ik, yv[tri_sv_ik], sv, su, yv[N + k])
                else
                    _sp_tree_triple(ss_uv, p_su_ik, su)
                end
                gain_vu += w_uk * triple
            end

            # Loss from <S_u I_v> due to u infected by k != v
            loss_uv = 0.0
            for (w_uk, idx_su_ik, tri_ii_kv, k) in loss_terms[2 * e - 1]
                p_su_ik = yv[idx_su_ik]
                triple = if tri_ii_kv > 0
                    _sp_kirkwood_triple(p_su_ik, si_uv, yv[tri_ii_kv], yv[N + k], su, yv[N + v])
                else
                    _sp_tree_triple(p_su_ik, si_uv, su)
                end
                loss_uv += w_uk * triple
            end

            # Loss from <S_v I_u> due to v infected by k != u
            loss_vu = 0.0
            for (w_vk, idx_sv_ik, tri_ii_ku, k) in loss_terms[2 * e]
                p_sv_ik = yv[idx_sv_ik]
                triple = if tri_ii_ku > 0
                    _sp_kirkwood_triple(p_sv_ik, si_vu, yv[tri_ii_ku], yv[N + k], sv, yv[N + u])
                else
                    _sp_tree_triple(p_sv_ik, si_vu, sv)
                end
                loss_vu += w_vk * triple
            end

            dy[off_SS + e] = -(gain_uv + gain_vu)
            dy[off_SI + 2 * e - 1] = gain_uv - loss_uv - (Wf[u, v] + γf[v]) * si_uv
            dy[off_SI + 2 * e]     = gain_vu - loss_vu - (Wf[v, u] + γf[u]) * si_vu

            if triangle_closure
                dy[off_II + e] = Wf[u, v] * si_uv + Wf[v, u] * si_vu +
                                 loss_uv + loss_vu - (γf[u] + γf[v]) * yv[off_II + e]
            end
        end
        return dy
    end

    n_t = length(ts)
    S_out = Matrix{Float64}(undef, n_t, N)
    I_out = Matrix{Float64}(undef, n_t, N)
    R_out = Matrix{Float64}(undef, n_t, N)

    k1 = similar(y); k2 = similar(y); k3 = similar(y); k4 = similar(y); yt = similar(y)
    t_cur = Float64(tspan[1])

    for (ti, t_target) in enumerate(ts)
        rem = t_target - t_cur
        if rem > 0.0
            h_lim = max_rate > 0.0 ? min(dt_max, 0.2 / max_rate) : dt_max
            n_sub = max(1, ceil(Int, rem / h_lim))
            h = rem / n_sub
            for _ in 1:n_sub
                rhs!(k1, y)
                @inbounds for idx in eachindex(y); yt[idx] = y[idx] + 0.5 * h * k1[idx]; end
                rhs!(k2, yt)
                @inbounds for idx in eachindex(y); yt[idx] = y[idx] + 0.5 * h * k2[idx]; end
                rhs!(k3, yt)
                @inbounds for idx in eachindex(y); yt[idx] = y[idx] + h * k3[idx]; end
                rhs!(k4, yt)
                @inbounds for idx in eachindex(y)
                    y[idx] += (h / 6.0) * (k1[idx] + 2.0 * k2[idx] + 2.0 * k3[idx] + k4[idx])
                end
            end
            t_cur = t_target
        end
        @inbounds for i in 1:N
            S_out[ti, i] = y[i]
            I_out[ti, i] = y[N + i]
            R_out[ti, i] = y[2N + i]
        end
    end

    return SharkeySolution(ts, S_out, I_out, R_out,
                           triangle_closure ? :pair_triangle_ode : :pair_ode)
end

"""
    sharkey_discrete_node(P, rec, founders, K; prior = nothing) -> SharkeySolution

Discrete-time individual-level node closure (individual-based mean-field
approximation, IBMFA) for synchronous discrete-time network SIR:

```text
S_i(t+1) = S_i(t) ∏_j (1 - P[i, j] I_j(t)),
I_i(t+1) = (1 - rec_i) I_i(t) + (S_i(t) - S_i(t+1)),
R_i(t+1) = R_i(t) + rec_i I_i(t).
```
"""
function sharkey_discrete_node(P::AbstractMatrix{<:Real},
                               rec::AbstractVector{<:Real},
                               founders::AbstractVector{<:Integer},
                               K::Integer;
                               prior = nothing)::SharkeySolution
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    s0, a0, r0 = _sp_build_prior(N, founders, prior)
    adj = _sp_sparse_adj(Pf)

    S = Matrix{Float64}(undef, Ki + 1, N)
    I = Matrix{Float64}(undef, Ki + 1, N)
    R = Matrix{Float64}(undef, Ki + 1, N)
    @inbounds for i in 1:N
        S[1, i] = s0[i]
        I[1, i] = a0[i]
        R[1, i] = r0[i]
    end

    @inbounds for k in 1:Ki
        for i in 1:N
            surv = 1.0
            nbrs = adj.in_nbrs[i]
            vals = adj.in_vals[i]
            for m in eachindex(nbrs)
                surv *= (1.0 - vals[m] * I[k, nbrs[m]])
            end
            s_new = S[k, i] * surv
            i_new = (1.0 - rf[i]) * I[k, i] + (S[k, i] - s_new)
            r_new = R[k, i] + rf[i] * I[k, i]
            S[k + 1, i] = s_new
            I[k + 1, i] = i_new
            R[k + 1, i] = r_new
        end
    end

    return SharkeySolution(Float64.(0:Ki), S, I, R, :discrete_node)
end

# Internal DMP kernel reused by both `sharkey_discrete_dmp` and `cutset_dmp_estimate`.
# Tracks cumulative message probability q_msg = 1 - theta and log-survival
# H = -log(Q_ext) - ∑ log1p(-q_msg) so rare-event transmission probabilities
# (e.g. p = 1e-17) never suffer subtractive cancellation near 1.
function _sp_run_discrete_dmp!(S::Matrix{Float64}, I::Matrix{Float64}, R::Matrix{Float64},
                               s0::Vector{Float64}, a0::Vector{Float64}, r0::Vector{Float64},
                               rf::Vector{Float64},
                               dir_edges::Vector{Tuple{Int, Int, Float64}},
                               in_eids::Vector{Vector{Int}},
                               Ki::Int,
                               log_Q_ext::Union{Nothing, Matrix{Float64}})
    N = length(s0)
    E = length(dir_edges)

    q_msg    = zeros(Float64, E)
    phi      = Vector{Float64}(undef, E)
    s_cav    = Vector{Float64}(undef, E)
    H_cav    = zeros(Float64, E)
    H_node   = zeros(Float64, N)
    @inbounds for e in 1:E
        j = dir_edges[e][1]
        phi[e] = a0[j]
        s_cav[e] = s0[j]
    end

    @inbounds for i in 1:N
        S[1, i] = s0[i]
        I[1, i] = a0[i]
        R[1, i] = r0[i]
    end

    @inbounds for k in 1:Ki
        # 1. Update cumulative message probabilities q_msg_{j -> i}(k) = 1 - theta_{j -> i}(k)
        for e in 1:E
            p_ij = dir_edges[e][3]
            q_new = q_msg[e] + p_ij * phi[e]
            q_msg[e] = q_new >= 1.0 ? 1.0 : q_new
        end

        # 2. Update cavity susceptibilities S_{j -> i}(k) and active-no-message probs phi_{j -> i}(k)
        for e in 1:E
            j, i, p_ij = dir_edges[e]
            s_old = s_cav[e]
            H_old = H_cav[e]
            if s0[j] <= 0.0
                s_new = 0.0
                inc = 0.0
            else
                H_new = log_Q_ext === nothing ? 0.0 : -log_Q_ext[k + 1, j]
                if isfinite(H_new)
                    for ein in in_eids[j]
                        dir_edges[ein][1] == i && continue
                        H_new -= _sp_log1m(q_msg[ein])
                        isinf(H_new) && break
                    end
                end
                if isinf(H_new)
                    s_new = 0.0
                    inc = s_old
                else
                    H_new = H_new < H_old ? H_old : H_new
                    dH = H_new - H_old
                    s_new = s0[j] * exp(-H_new)
                    inc = s_old * (-expm1(-dH))
                end
                H_cav[e] = H_new
            end
            s_cav[e] = s_new
            ph = (1.0 - p_ij) * (1.0 - rf[j]) * phi[e] + inc
            phi[e] = ph > 0.0 ? ph : 0.0
        end

        # 3. Full node marginals at step k
        for i in 1:N
            s_prev = S[k, i]
            i_prev = I[k, i]
            r_prev = R[k, i]
            if s0[i] <= 0.0
                s_new = 0.0
                inc = 0.0
            else
                H_old = H_node[i]
                H_new = log_Q_ext === nothing ? 0.0 : -log_Q_ext[k + 1, i]
                if isfinite(H_new)
                    for ein in in_eids[i]
                        H_new -= _sp_log1m(q_msg[ein])
                        isinf(H_new) && break
                    end
                end
                if isinf(H_new)
                    s_new = 0.0
                    inc = s_prev
                else
                    H_new = H_new < H_old ? H_old : H_new
                    dH = H_new - H_old
                    s_new = s0[i] * exp(-H_new)
                    inc = s_prev * (-expm1(-dH))
                end
                H_node[i] = H_new
            end
            i_new = (1.0 - rf[i]) * i_prev + inc
            r_new = r_prev + rf[i] * i_prev
            sn, an, rn = _sp_normalize_triple(s_new, i_new, r_new)
            S[k + 1, i] = sn
            I[k + 1, i] = an
            R[k + 1, i] = rn
        end
    end
    return nothing
end

"""
    sharkey_discrete_dmp(P, rec, founders, K; prior = nothing,
                         external_survival = nothing) -> SharkeySolution

Discrete-time Dynamic Message Passing (Karrer–Newman / Wilkinson–Sharkey /
Lokhov et al. 2015) for synchronous discrete-time network SIR:

```text
θ_{j→i}(t+1) = θ_{j→i}(t) - P[i, j] φ_{j→i}(t),
S_{j→i}(t+1) = s_{j,0} Q_j^{ext}(t+1) ∏_{k ∈ N_in(j) \\ {i}} θ_{k→j}(t+1),
φ_{j→i}(t+1) = (1 - P[i, j])(1 - rec_j) φ_{j→i}(t) + (S_{j→i}(t) - S_{j→i}(t+1)).
```

Provably **100% exact** (to machine precision) on every undirected tree or
polytree for multi-step SIR with arbitrary recovery probabilities `rec ∈ [0, 1]^N`
and arbitrary independent initial priors. Optional `external_survival` is a
`(K + 1) × N` matrix whose row `t + 1` gives the cumulative external survival
probability `Q_i^{ext}(t) ∈ [0, 1]` up to step `t` (must satisfy
`Q_i^{ext}(0) == 1` and `Q_i^{ext}(t+1) <= Q_i^{ext}(t)`). Exactness with
non-trivial `external_survival` requires external first-offer processes to be
mutually independent across nodes and independent of internal forest randomness
(e.g., conditional on a realized upstream cutset history).
"""
function sharkey_discrete_dmp(P::AbstractMatrix{<:Real},
                              rec::AbstractVector{<:Real},
                              founders::AbstractVector{<:Integer},
                              K::Integer;
                              prior = nothing,
                              external_survival = nothing)::SharkeySolution
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    s0, a0, r0 = _sp_build_prior(N, founders, prior)

    log_Q_ext = if external_survival === nothing
        nothing
    else
        size(external_survival) == (Ki + 1, N) ||
            throw(ArgumentError("external_survival must have size ($(Ki + 1), $N); got $(size(external_survival))."))
        Qf = Matrix{Float64}(external_survival)
        @inbounds for i in 1:N
            v0 = Qf[1, i]
            (isfinite(v0) && abs(v0 - 1.0) <= 1e-12) ||
                throw(ArgumentError("external_survival[1, $i] = $v0 must equal 1.0 at step 0."))
            prev = 1.0
            for row in 2:(Ki + 1)
                v = Qf[row, i]
                (isfinite(v) && 0.0 <= v <= 1.0) ||
                    throw(ArgumentError("external_survival[$row, $i] = $v must lie in [0, 1]."))
                v <= prev + 1e-15 ||
                    throw(ArgumentError("external_survival must be non-increasing in time; column $i increased from $prev to $v at row $row."))
                if v > prev
                    Qf[row, i] = prev
                else
                    prev = v
                end
            end
        end
        logQ = Matrix{Float64}(undef, Ki + 1, N)
        @inbounds for idx in eachindex(Qf)
            v = Qf[idx]
            logQ[idx] = v <= 0.0 ? -Inf : (v >= 1.0 ? 0.0 : log(v))
        end
        logQ
    end

    dir_edges = Tuple{Int, Int, Float64}[]
    in_eids = [Int[] for _ in 1:N]
    for j in 1:N, i in 1:N
        p_ij = Pf[i, j]
        if p_ij > 0.0
            push!(dir_edges, (j, i, p_ij))
            push!(in_eids[i], length(dir_edges))
        end
    end

    S = Matrix{Float64}(undef, Ki + 1, N)
    I = Matrix{Float64}(undef, Ki + 1, N)
    R = Matrix{Float64}(undef, Ki + 1, N)
    _sp_run_discrete_dmp!(S, I, R, s0, a0, r0, rf, dir_edges, in_eids, Ki, log_Q_ext)
    return SharkeySolution(Float64.(0:Ki), S, I, R, :discrete_dmp)
end

# ---------------------------------------------------------------------------
# Prototype 2: Forward Rao–Blackwell (`ForwardSIR`, `CTForwardSIR`) +
#              Exact Ancestral-Cutset Rao–Blackwellized Message Passing
# ---------------------------------------------------------------------------

"""
    ForwardSIR

Sparse, zero-allocation-per-step Forward Rao–Blackwell state-probability agent
simulator for synchronous discrete-time network SIR. Conditioned on the
auxiliary potential-offer filtration `F_t`, the joint distribution across all
nodes factorizes as `∏_i π_i(t)` where `π_i(t) = (s[i], a[i], r[i])`.

- Certainly infectious sources (`s[j] == 0, r[j] == 0, a[j] == 1`) are
  integrated analytically into downstream survival without sampling.
- Uncertain sources (`0 < a[j] < 1`) sample outgoing potential offer sets `A_j`
  via exact rejection-free sequential conditioning and update `(s[j], a[j], r[j])`
  by Bayes' rule.
"""
mutable struct ForwardSIR
    N::Int
    out_nbrs::Vector{Vector{Int}}
    out_vals::Vector{Vector{Float64}}
    out_log_q_all::Vector{Float64}
    out_suf_log_q::Vector{Vector{Float64}}
    rec::Vector{Float64}
    s::Vector{Float64}
    a::Vector{Float64}
    r::Vector{Float64}
    step::Int
    # Reusable scratch buffers
    _hit::BitVector
    _log_pressure::Vector{Float64}
    _s_tilde::Vector{Float64}
    _a_tilde::Vector{Float64}
    _r_tilde::Vector{Float64}
end

function ForwardSIR(P::AbstractMatrix{<:Real},
                    rec::AbstractVector{<:Real},
                    founders::AbstractVector{<:Integer};
                    prior = nothing)
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    s0, a0, r0 = _sp_build_prior(N, founders, prior)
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

    return ForwardSIR(N, adj.out_nbrs, adj.out_vals, out_log_q_all, out_suf_log_q,
                      rf, s0, a0, r0, 0,
                      falses(N), zeros(Float64, N),
                      zeros(Float64, N), zeros(Float64, N), zeros(Float64, N))
end

function Base.copy(st::ForwardSIR)::ForwardSIR
    return ForwardSIR(st.N, st.out_nbrs, st.out_vals, st.out_log_q_all, st.out_suf_log_q,
                      st.rec, copy(st.s), copy(st.a), copy(st.r), st.step,
                      falses(st.N), zeros(Float64, st.N),
                      zeros(Float64, st.N), zeros(Float64, st.N), zeros(Float64, st.N))
end

function _sp_copy_state!(dst::ForwardSIR, src::ForwardSIR)
    copyto!(dst.s, src.s)
    copyto!(dst.a, src.a)
    copyto!(dst.r, src.r)
    dst.step = src.step
    return dst
end

"""
    state_probabilities(st::ForwardSIR) -> NamedTuple

Return `(S = copy(st.s), I = copy(st.a), R = copy(st.r))` at `st.step`.
"""
function state_probabilities(st::ForwardSIR)
    return (S = copy(st.s), I = copy(st.a), R = copy(st.r))
end

# Exact rejection-free sampling of a non-empty subset A_j from independent
# Bernoulli(probs[k]) given A_j != ∅, marking hit[nbrs[k]] = true.
@inline function _sp_sample_nonempty_offers!(hit::BitVector,
                                             nbrs::Vector{Int},
                                             probs::Vector{Float64},
                                             suf_log_q::Vector{Float64},
                                             rng::AbstractRNG)
    any_hit = false
    d = length(nbrs)
    @inbounds for k in 1:d
        pk = probs[k]
        if any_hit
            if rand(rng) < pk
                hit[nbrs[k]] = true
            end
        else
            if k == d
                hit[nbrs[k]] = true
                any_hit = true
            else
                denom = _sp_one_minus_exp(_sp_log1m(pk) + suf_log_q[k])
                p_cond = denom > 0.0 ? min(1.0, pk / denom) : 1.0
                if rand(rng) < p_cond
                    hit[nbrs[k]] = true
                    any_hit = true
                end
            end
        end
    end
    return nothing
end

"""
    advance_state!(st::ForwardSIR, rng::AbstractRNG = Random.default_rng();
                   isolated::Union{Nothing, BitVector} = nothing) -> ForwardSIR

Advance `st` by one exact Rao–Blackwellized discrete-time SIR step in place.
If `isolated` is provided, any node `j` with `isolated[j] == true` neither
transmits nor receives new infections during this step (while still undergoing
normal recovery if infectious).
"""
function advance_state!(st::ForwardSIR, rng::AbstractRNG = Random.default_rng();
                        isolated::Union{Nothing, BitVector} = nothing)::ForwardSIR
    N = st.N
    if isolated !== nothing && length(isolated) != N
        throw(DimensionMismatch("isolated mask has length $(length(isolated)); expected $N."))
    end
    hit = st._hit
    log_pressure = st._log_pressure
    s_t = st._s_tilde
    a_t = st._a_tilde
    r_t = st._r_tilde

    fill!(hit, false)
    fill!(log_pressure, 0.0)
    copyto!(s_t, st.s)
    copyto!(a_t, st.a)
    copyto!(r_t, st.r)

    @inbounds for j in 1:N
        isolated !== nothing && isolated[j] && continue
        aj = st.a[j]
        aj <= 0.0 && continue
        nbrs = st.out_nbrs[j]
        isempty(nbrs) && continue
        probs = st.out_vals[j]

        if st.s[j] <= 0.0 && st.r[j] <= 0.0
            # Certainly infectious: integrate analytically in log-survival without cancellation
            for k in eachindex(nbrs)
                log_pressure[nbrs[k]] += _sp_log1m(probs[k])
            end
        else
            lq_all = st.out_log_q_all[j]
            q_all = exp(lq_all)
            p_any = aj * _sp_one_minus_exp(lq_all)
            if p_any <= 0.0 || rand(rng) >= p_any
                # Empty potential-offer set (silence): exact Bayes update
                Z = (1.0 - aj) + aj * q_all
                if Z > 0.0
                    invZ = 1.0 / Z
                    s_t[j] = st.s[j] * invZ
                    a_t[j] = (aj * q_all) * invZ
                    r_t[j] = st.r[j] * invZ
                end
            else
                # Non-empty potential-offer set: node j is certainly infectious
                s_t[j] = 0.0
                a_t[j] = 1.0
                r_t[j] = 0.0
                _sp_sample_nonempty_offers!(hit, nbrs, probs, st.out_suf_log_q[j], rng)
            end
        end
    end

    @inbounds for i in 1:N
        is_iso = isolated !== nothing && isolated[i]
        ei = is_iso ? 1.0 : (hit[i] ? 0.0 : exp(log_pressure[i]))
        one_minus_ei = is_iso ? 0.0 : (hit[i] ? 1.0 : _sp_one_minus_exp(log_pressure[i]))
        si = s_t[i]
        ai = a_t[i]
        ri = r_t[i]
        gi = st.rec[i]
        sn, an, rn = _sp_normalize_triple(
            si * ei,
            ai * (1.0 - gi) + si * one_minus_ei,
            ri + ai * gi
        )
        st.s[i] = sn
        st.a[i] = an
        st.r[i] = rn
    end

    st.step += 1
    return st
end

"""
    forward_sir_estimate(P, rec, founders, K; replicates = 1000, seed = 1, prior = nothing)

Monte Carlo estimator of individual state probabilities `(S, I, R)` over steps
`0:K` using `ForwardSIR`. Returns `(steps, S, I, R, se_S, se_I, se_R, replicates)`.
"""
function forward_sir_estimate(P::AbstractMatrix{<:Real},
                              rec::AbstractVector{<:Real},
                              founders::AbstractVector{<:Integer},
                              K::Integer;
                              replicates::Integer = 1000,
                              seed::Integer = 1,
                              prior = nothing)
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    M = Int(replicates)
    M >= 1 || throw(ArgumentError("replicates must be >= 1; got $replicates."))
    base = ForwardSIR(Pf, rf, founders; prior = prior)
    st = copy(base)

    mean_S = zeros(Float64, Ki + 1, N); m2_S = zeros(Float64, Ki + 1, N)
    mean_I = zeros(Float64, Ki + 1, N); m2_I = zeros(Float64, Ki + 1, N)
    mean_R = zeros(Float64, Ki + 1, N); m2_R = zeros(Float64, Ki + 1, N)

    rng = MersenneTwister(Int(seed))
    @inbounds for rep in 1:M
        _sp_copy_state!(st, base)
        inv_r = 1.0 / rep
        for i in 1:N
            dS = st.s[i] - mean_S[1, i]; mean_S[1, i] += dS * inv_r; m2_S[1, i] += dS * (st.s[i] - mean_S[1, i])
            dI = st.a[i] - mean_I[1, i]; mean_I[1, i] += dI * inv_r; m2_I[1, i] += dI * (st.a[i] - mean_I[1, i])
            dR = st.r[i] - mean_R[1, i]; mean_R[1, i] += dR * inv_r; m2_R[1, i] += dR * (st.r[i] - mean_R[1, i])
        end
        for k in 1:Ki
            advance_state!(st, rng)
            row = k + 1
            for i in 1:N
                dS = st.s[i] - mean_S[row, i]; mean_S[row, i] += dS * inv_r; m2_S[row, i] += dS * (st.s[i] - mean_S[row, i])
                dI = st.a[i] - mean_I[row, i]; mean_I[row, i] += dI * inv_r; m2_I[row, i] += dI * (st.a[i] - mean_I[row, i])
                dR = st.r[i] - mean_R[row, i]; mean_R[row, i] += dR * inv_r; m2_R[row, i] += dR * (st.r[i] - mean_R[row, i])
            end
        end
    end

    denom = M > 1 ? Float64(M * (M - 1)) : 1.0
    se_S = M > 1 ? sqrt.(max.(m2_S, 0.0) ./ denom) : fill(NaN, Ki + 1, N)
    se_I = M > 1 ? sqrt.(max.(m2_I, 0.0) ./ denom) : fill(NaN, Ki + 1, N)
    se_R = M > 1 ? sqrt.(max.(m2_R, 0.0) ./ denom) : fill(NaN, Ki + 1, N)
    return (steps = collect(0:Ki), S = mean_S, I = mean_I, R = mean_R,
            se_S = se_S, se_I = se_I, se_R = se_R, replicates = M)
end

"""
    plain_discrete_sir_estimate(P, rec, founders, K; replicates = 1000, seed = 1, prior = nothing)

Standard indicator Monte Carlo estimator for synchronous discrete-time network
SIR (baseline comparator for `forward_sir_estimate` and `cutset_dmp_estimate`).
"""
function plain_discrete_sir_estimate(P::AbstractMatrix{<:Real},
                                     rec::AbstractVector{<:Real},
                                     founders::AbstractVector{<:Integer},
                                     K::Integer;
                                     replicates::Integer = 1000,
                                     seed::Integer = 1,
                                     prior = nothing)
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    M = Int(replicates)
    M >= 1 || throw(ArgumentError("replicates must be >= 1; got $replicates."))
    s0, a0, _ = _sp_build_prior(N, founders, prior)
    adj = _sp_sparse_adj(Pf)

    cnt_S = zeros(Int, Ki + 1, N)
    cnt_I = zeros(Int, Ki + 1, N)
    cnt_R = zeros(Int, Ki + 1, N)
    x = Vector{Int8}(undef, N)
    xn = Vector{Int8}(undef, N)
    rng = MersenneTwister(Int(seed))

    @inbounds for _ in 1:M
        for i in 1:N
            u = rand(rng)
            if u < s0[i]
                x[i] = 0
                cnt_S[1, i] += 1
            elseif u < s0[i] + a0[i]
                x[i] = 1
                cnt_I[1, i] += 1
            else
                x[i] = 2
                cnt_R[1, i] += 1
            end
        end
        for k in 1:Ki
            for i in 1:N
                xi = x[i]
                if xi == 0
                    lsurv = 0.0
                    nbrs = adj.in_nbrs[i]
                    vals = adj.in_vals[i]
                    for m in eachindex(nbrs)
                        if x[nbrs[m]] == 1
                            lsurv += _sp_log1m(vals[m])
                        end
                    end
                    p_inf = _sp_one_minus_exp(lsurv)
                    xn[i] = (p_inf > 0.0 && rand(rng) < p_inf) ? Int8(1) : Int8(0)
                elseif xi == 1
                    xn[i] = (rf[i] > 0.0 && rand(rng) < rf[i]) ? Int8(2) : Int8(1)
                else
                    xn[i] = Int8(2)
                end
            end
            copyto!(x, xn)
            row = k + 1
            for i in 1:N
                xi = x[i]
                if xi == 0
                    cnt_S[row, i] += 1
                elseif xi == 1
                    cnt_I[row, i] += 1
                else
                    cnt_R[row, i] += 1
                end
            end
        end
    end

    mean_S = cnt_S ./ M
    mean_I = cnt_I ./ M
    mean_R = cnt_R ./ M
    se_S = M > 1 ? sqrt.(mean_S .* (1.0 .- mean_S) ./ (M - 1)) : fill(NaN, Ki + 1, N)
    se_I = M > 1 ? sqrt.(mean_I .* (1.0 .- mean_I) ./ (M - 1)) : fill(NaN, Ki + 1, N)
    se_R = M > 1 ? sqrt.(mean_R .* (1.0 .- mean_R) ./ (M - 1)) : fill(NaN, Ki + 1, N)
    return (steps = collect(0:Ki), S = mean_S, I = mean_I, R = mean_R,
            se_S = se_S, se_I = se_I, se_R = se_R, replicates = M)
end

# ---------------------------------------------------------------------------
# Continuous-Time Forward Rao–Blackwell PDMP (`CTForwardSIR`)
# ---------------------------------------------------------------------------

"""
    CTForwardSIR

Exact continuous-time Forward Rao–Blackwell piecewise-deterministic Markov
process (Wonham/Zakai filter on `(Δ²)^N`) for Markov network SIR using lazy
analytic silence evolution and a `BinaryMinHeap` next-potential-offer queue
(`O(log N)` per jump).
"""
mutable struct CTForwardSIR
    N::Int
    out_nbrs::Vector{Vector{Int}}
    out_cum_probs::Vector{Vector{Float64}}
    out_rate::Vector{Float64}
    γ::Vector{Float64}
    s::Vector{Float64}
    a::Vector{Float64}
    r::Vector{Float64}
    last_t::Vector{Float64}
    version::Vector{Int}
    t::Float64
    heap::BinaryMinHeap{Tuple{Float64, Int, Int}}
end

@inline function _sp_ct_advance_node!(st::CTForwardSIR, j::Int, t_now::Float64)
    dt = t_now - st.last_t[j]
    dt <= 0.0 && return nothing
    aj = st.a[j]
    if aj > 0.0
        gj = st.γ[j]
        lam = st.out_rate[j]
        tot = gj + lam
        if tot > 0.0
            e = exp(-tot * dt)
            one_minus_e = -expm1(-tot * dt)
            u_s = st.s[j]
            u_i = aj * e
            u_r = st.r[j] + aj * (gj / tot) * one_minus_e
            sn, an, rn = _sp_normalize_triple(u_s, u_i, u_r)
            st.s[j] = sn
            st.a[j] = an
            st.r[j] = rn
        end
    end
    st.last_t[j] = t_now
    return nothing
end

@inline function _sp_ct_schedule_node!(st::CTForwardSIR, j::Int, rng::AbstractRNG)
    st.version[j] += 1
    ver = st.version[j]
    aj = st.a[j]
    lam = st.out_rate[j]
    (aj > 0.0 && lam > 0.0) || return nothing
    tot = st.γ[j] + lam
    p_max = aj * (lam / tot)
    u = rand(rng)
    if u < p_max
        τ = -log1p(-u / p_max) / tot
        t_fire = st.last_t[j] + τ
        if isfinite(t_fire)
            push!(st.heap, (t_fire, j, ver))
        end
    end
    return nothing
end

function CTForwardSIR(W::AbstractMatrix{<:Real},
                      γ::AbstractVector{<:Real},
                      founders::AbstractVector{<:Integer};
                      prior = nothing,
                      rng::AbstractRNG = Random.default_rng())
    Wf = _sp_validate_rate_matrix(W)
    N = size(Wf, 1)
    γf = _sp_validate_rec_rates(γ, N)
    s0, a0, r0 = _sp_build_prior(N, founders, prior)
    adj = _sp_sparse_adj(Wf)

    out_rate = Vector{Float64}(undef, N)
    out_cum_probs = Vector{Vector{Float64}}(undef, N)
    for j in 1:N
        vals = adj.out_vals[j]
        tot = sum(vals; init = 0.0)
        out_rate[j] = tot
        if tot > 0.0
            cp = Vector{Float64}(undef, length(vals))
            acc = 0.0
            for k in eachindex(vals)
                acc += vals[k] / tot
                cp[k] = acc
            end
            cp[end] = 1.0
            out_cum_probs[j] = cp
        else
            out_cum_probs[j] = Float64[]
        end
    end

    st = CTForwardSIR(N, adj.out_nbrs, out_cum_probs, out_rate, γf,
                      s0, a0, r0, zeros(Float64, N), zeros(Int, N),
                      0.0, BinaryMinHeap{Tuple{Float64, Int, Int}}())
    for j in 1:N
        _sp_ct_schedule_node!(st, j, rng)
    end
    return st
end

"""
    advance_ct_to!(st::CTForwardSIR, t_target::Real, rng::AbstractRNG = Random.default_rng()) -> CTForwardSIR

Advance a `CTForwardSIR` PDMP state exactly to continuous time `t_target >= st.t`.
"""
function advance_ct_to!(st::CTForwardSIR, t_target::Real,
                        rng::AbstractRNG = Random.default_rng())::CTForwardSIR
    tf = Float64(t_target)
    (isfinite(tf) && tf >= st.t) ||
        throw(ArgumentError("t_target must be finite and >= st.t ($(st.t)); got $t_target."))

    while !isempty(st.heap)
        t_ev, j, ver = first(st.heap)
        t_ev > tf && break
        pop!(st.heap)
        ver == st.version[j] || continue

        st.t = t_ev
        # Source j fired a potential contact => j is certainly I at t_ev
        st.s[j] = 0.0
        st.a[j] = 1.0
        st.r[j] = 0.0
        st.last_t[j] = t_ev

        # Choose target i ~ W[i, j] / out_rate[j]
        nbrs = st.out_nbrs[j]
        cp = st.out_cum_probs[j]
        u = rand(rng)
        idx = searchsortedfirst(cp, u)
        idx = idx > length(nbrs) ? length(nbrs) : idx
        target = nbrs[idx]

        # Advance target lazily to t_ev and transfer its S mass into I
        _sp_ct_advance_node!(st, target, t_ev)
        if st.s[target] > 0.0
            st.a[target] += st.s[target]
            st.s[target] = 0.0
            _sp_ct_schedule_node!(st, target, rng)
        end

        # Reschedule source j from its reset (0, 1, 0) state
        _sp_ct_schedule_node!(st, j, rng)
    end

    st.t = tf
    for i in 1:st.N
        _sp_ct_advance_node!(st, i, tf)
    end
    return st
end

"""
    state_probabilities(st::CTForwardSIR) -> NamedTuple

Return `(S = copy(st.s), I = copy(st.a), R = copy(st.r))` at `st.t`.
"""
function state_probabilities(st::CTForwardSIR)
    return (S = copy(st.s), I = copy(st.a), R = copy(st.r))
end

"""
    ct_forward_sir_estimate(W, γ, founders, times; replicates = 1000, seed = 1, prior = nothing)

Monte Carlo estimator of continuous-time network SIR marginal state
probabilities at sorted `times` using `CTForwardSIR`.
"""
function ct_forward_sir_estimate(W::AbstractMatrix{<:Real},
                                 γ::AbstractVector{<:Real},
                                 founders::AbstractVector{<:Integer},
                                 times::AbstractVector{<:Real};
                                 replicates::Integer = 1000,
                                 seed::Integer = 1,
                                 prior = nothing)
    Wf = _sp_validate_rate_matrix(W)
    N = size(Wf, 1)
    γf = _sp_validate_rec_rates(γ, N)
    ts = Float64.(collect(times))
    (!isempty(ts) && all(isfinite, ts) && issorted(ts) && ts[1] >= 0.0) ||
        throw(ArgumentError("times must be non-empty, finite, sorted, and >= 0."))
    M = Int(replicates)
    M >= 1 || throw(ArgumentError("replicates must be >= 1; got $replicates."))

    n_t = length(ts)
    mean_S = zeros(Float64, n_t, N); m2_S = zeros(Float64, n_t, N)
    mean_I = zeros(Float64, n_t, N); m2_I = zeros(Float64, n_t, N)
    mean_R = zeros(Float64, n_t, N); m2_R = zeros(Float64, n_t, N)

    rng = MersenneTwister(Int(seed))
    for rep in 1:M
        st = CTForwardSIR(Wf, γf, founders; prior = prior, rng = rng)
        inv_r = 1.0 / rep
        for (ti, t_val) in enumerate(ts)
            advance_ct_to!(st, t_val, rng)
            @inbounds for i in 1:N
                dS = st.s[i] - mean_S[ti, i]; mean_S[ti, i] += dS * inv_r; m2_S[ti, i] += dS * (st.s[i] - mean_S[ti, i])
                dI = st.a[i] - mean_I[ti, i]; mean_I[ti, i] += dI * inv_r; m2_I[ti, i] += dI * (st.a[i] - mean_I[ti, i])
                dR = st.r[i] - mean_R[ti, i]; mean_R[ti, i] += dR * inv_r; m2_R[ti, i] += dR * (st.r[i] - mean_R[ti, i])
            end
        end
    end

    denom = M > 1 ? Float64(M * (M - 1)) : 1.0
    se_S = M > 1 ? sqrt.(max.(m2_S, 0.0) ./ denom) : fill(NaN, n_t, N)
    se_I = M > 1 ? sqrt.(max.(m2_I, 0.0) ./ denom) : fill(NaN, n_t, N)
    se_R = M > 1 ? sqrt.(max.(m2_R, 0.0) ./ denom) : fill(NaN, n_t, N)
    return (times = ts, S = mean_S, I = mean_I, R = mean_R,
            se_S = se_S, se_I = se_I, se_R = se_R, replicates = M)
end

# ---------------------------------------------------------------------------
# Exact Ancestral-Cutset Rao–Blackwellized Message Passing
# ---------------------------------------------------------------------------

function _sp_undirected_2core(N::Int, u_adj::Vector{Vector{Int}}, active::BitVector)::Vector{Int}
    deg = zeros(Int, N)
    in_core = copy(active)
    queue = Int[]
    for v in 1:N
        in_core[v] || continue
        d = 0
        for nb in u_adj[v]
            in_core[nb] && (d += 1)
        end
        deg[v] = d
        if d <= 1
            push!(queue, v)
        end
    end
    head = 1
    while head <= length(queue)
        v = queue[head]; head += 1
        in_core[v] || continue
        in_core[v] = false
        for nb in u_adj[v]
            in_core[nb] || continue
            deg[nb] -= 1
            if deg[nb] <= 1
                push!(queue, nb)
            end
        end
    end
    return findall(in_core)
end

function _sp_ancestors_in_mask(v::Int, in_nbrs::Vector{Vector{Int}}, mask::BitVector)::Vector{Int}
    seen = falses(length(mask))
    seen[v] = true
    anc = Int[v]
    head = 1
    while head <= length(anc)
        u = anc[head]; head += 1
        for p in in_nbrs[u]
            if mask[p] && !seen[p]
                seen[p] = true
                push!(anc, p)
            end
        end
    end
    return anc
end

"""
    find_ancestral_cutset(P; user_cutset = nothing) -> NamedTuple

Partition `1:N` into `(cutset, forest)` such that:
1. The induced subgraph on `forest` has **no undirected cycles** (it is an
   undirected forest), and
2. No directed edge `(u -> c)` with `P[c, u] > 0` goes from `u ∈ forest` into
   `c ∈ cutset` (`cutset` is ancestrally closed).

When `P` is an undirected tree or polytree, returns `cutset = Int[]`,
`forest = collect(1:N)`. On a DAG such as a diamond `1 -> 2 -> {3, 4} -> 5`,
greedily selects the cycle-breaking vertex with minimal ancestral closure
(`cutset = [1, 2]`, `forest = [3, 4, 5]`).
"""
function find_ancestral_cutset(P::AbstractMatrix{<:Real}; user_cutset = nothing)
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    adj = _sp_sparse_adj(Pf)

    # Underlying undirected adjacency (deduplicated)
    u_adj = [Int[] for _ in 1:N]
    for i in 1:N, j in (i + 1):N
        if Pf[i, j] > 0.0 || Pf[j, i] > 0.0
            push!(u_adj[i], j)
            push!(u_adj[j], i)
        end
    end

    in_F = trues(N)
    if user_cutset !== nothing
        for v in user_cutset
            vi = Int(v)
            (1 <= vi <= N) || throw(BoundsError(1:N, vi))
            for a in _sp_ancestors_in_mask(vi, adj.in_nbrs, in_F)
                in_F[a] = false
            end
        end
        core = _sp_undirected_2core(N, u_adj, in_F)
        isempty(core) || throw(ArgumentError(
            "user_cutset (plus its ancestors) does not break all undirected cycles; remaining 2-core nodes: $core."))
        return (cutset = findall(!, in_F), forest = findall(in_F))
    end

    while true
        core = _sp_undirected_2core(N, u_adj, in_F)
        isempty(core) && break
        core_set = falses(N)
        for v in core; core_set[v] = true; end

        best_v = core[1]
        best_anc = _sp_ancestors_in_mask(best_v, adj.in_nbrs, in_F)
        best_sz = length(best_anc)
        best_deg = count(nb -> core_set[nb], u_adj[best_v])

        for idx in 2:length(core)
            v = core[idx]
            anc = _sp_ancestors_in_mask(v, adj.in_nbrs, in_F)
            sz = length(anc)
            deg = count(nb -> core_set[nb], u_adj[v])
            if sz < best_sz || (sz == best_sz && deg > best_deg)
                best_v = v
                best_anc = anc
                best_sz = sz
                best_deg = deg
            end
        end
        for a in best_anc
            in_F[a] = false
        end
    end

    return (cutset = findall(!, in_F), forest = findall(in_F))
end

"""
    cutset_dmp_estimate(P, rec, founders, K; cutset = nothing,
                        cutset_mode = :forward, replicates = 1000,
                        seed = 1, prior = nothing)

Exact Cycle-Breaking (Ancestral-Cutset) Rao–Blackwellized Message Passing for
synchronous discrete-time network SIR:
- Partitions nodes into an ancestrally closed cycle cutset `C` and a downstream
  undirected forest `F = V \\ C` (with no edges from `F` into `C`).
- If `C` is empty (any tree or polytree), runs deterministic exact discrete DMP
  once with **zero variance** (`replicates_used = 1`).
- Otherwise samples the autonomous dynamics on `C` and runs **exact deterministic
  discrete DMP** across `F` conditioned on the realized external survival from `C`:
  - `cutset_mode = :forward` (default): runs `ForwardSIR` on `C` (preserving
    full Rao–Blackwellization on cutset marginals `C`, reducing seamlessly to
    full `ForwardSIR` when `F = ∅`).
  - `cutset_mode = :state`: samples exact discrete trajectories `X_C(0:K)` on
    `C`, keeping all outgoing `C -> F` transmissions analytically Rao–Blackwellized
    inside `Q_F^{ext}(t)`. Because the two conditioning filtrations are not
    universally nested, neither mode dominates across every estimand; `:state`
    can reduce variance on downstream forest targets when `C` is a small
    upstream bottleneck (e.g. a diamond sink), whereas `:forward` retains lower
    variance on cutset marginals themselves.
"""
function cutset_dmp_estimate(P::AbstractMatrix{<:Real},
                             rec::AbstractVector{<:Real},
                             founders::AbstractVector{<:Integer},
                             K::Integer;
                             cutset = nothing,
                             cutset_mode::Symbol = :forward,
                             replicates::Integer = 1000,
                             seed::Integer = 1,
                             prior = nothing)
    (cutset_mode === :forward || cutset_mode === :state) ||
        throw(ArgumentError("cutset_mode must be :forward or :state; got :$cutset_mode."))
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    M = Int(replicates)
    M >= 1 || throw(ArgumentError("replicates must be >= 1; got $replicates."))
    s0, a0, r0 = _sp_build_prior(N, founders, prior)

    part = find_ancestral_cutset(Pf; user_cutset = cutset)
    C = part.cutset
    F = part.forest
    nC = length(C)
    nF = length(F)

    # Case 1: Tree / polytree -> 100% exact deterministic DMP, zero variance!
    if nC == 0
        dmp = sharkey_discrete_dmp(Pf, rf, founders, Ki; prior = prior)
        z = zeros(Float64, Ki + 1, N)
        return (steps = collect(0:Ki), S = dmp.S, I = dmp.I, R = dmp.R,
                se_S = z, se_I = z, se_R = z,
                cutset = C, forest = F, cutset_mode = cutset_mode,
                replicates_used = 1)
    end

    # Case 2: Entire graph in cutset -> forward mode is exact ForwardSIR; state mode is plain SIR
    if nF == 0
        est = cutset_mode === :forward ?
            forward_sir_estimate(Pf, rf, founders, Ki; replicates = M, seed = seed, prior = prior) :
            plain_discrete_sir_estimate(Pf, rf, founders, Ki; replicates = M, seed = seed, prior = prior)
        return (steps = est.steps, S = est.S, I = est.I, R = est.R,
                se_S = est.se_S, se_I = est.se_I, se_R = est.se_R,
                cutset = C, forest = F, cutset_mode = cutset_mode,
                replicates_used = M)
    end

    # Case 3: Non-empty cutset C and non-empty downstream forest F
    # Local index maps
    c_pos = zeros(Int, N)
    for (ci, v) in enumerate(C); c_pos[v] = ci; end
    f_pos = zeros(Int, N)
    for (fi, v) in enumerate(F); f_pos[v] = fi; end

    # Forest subproblem structures for exact DMP
    s0_F = Float64[s0[v] for v in F]
    a0_F = Float64[a0[v] for v in F]
    r0_F = Float64[r0[v] for v in F]
    rf_F = Float64[rf[v] for v in F]
    dir_edges_F = Tuple{Int, Int, Float64}[]
    in_eids_F = [Int[] for _ in 1:nF]
    for fj in 1:nF, fi in 1:nF
        p_ij = Pf[F[fi], F[fj]]
        if p_ij > 0.0
            push!(dir_edges_F, (fj, fi, p_ij))
            push!(in_eids_F[fi], length(dir_edges_F))
        end
    end

    # Cutset outgoing edges: to both C (encoded 1:nC) and F (encoded nC+1:nC+nF)
    # In :forward mode, ForwardSIR on C includes outgoing edges into F so that
    # potential offers to F refine Bayes updates on C and drive exact external hits into F.
    c_out_nbrs = [Int[] for _ in 1:nC]
    c_out_vals = [Float64[] for _ in 1:nC]
    c_out_log_q_all = Vector{Float64}(undef, nC)
    c_out_suf_log_q = Vector{Vector{Float64}}(undef, nC)
    # Also precompute C -> F edges and C -> C incoming edges for :state mode
    cf_out_f = [Int[] for _ in 1:nC]
    cf_out_logq = [Float64[] for _ in 1:nC]
    cc_in_c  = [Int[] for _ in 1:nC]
    cc_in_p  = [Float64[] for _ in 1:nC]

    for ci in 1:nC
        u = C[ci]
        for cj in 1:nC
            v = C[cj]
            p_vu = Pf[v, u]
            if p_vu > 0.0
                push!(c_out_nbrs[ci], cj)
                push!(c_out_vals[ci], p_vu)
                push!(cc_in_c[cj], ci)
                push!(cc_in_p[cj], p_vu)
            end
        end
        for fi in 1:nF
            v = F[fi]
            p_vu = Pf[v, u]
            if p_vu > 0.0
                push!(c_out_nbrs[ci], nC + fi)
                push!(c_out_vals[ci], p_vu)
                push!(cf_out_f[ci], fi)
                push!(cf_out_logq[ci], _sp_log1m(p_vu))
            end
        end
        probs = c_out_vals[ci]
        d = length(probs)
        suf = Vector{Float64}(undef, d)
        acc = 0.0
        for m in d:-1:1
            suf[m] = acc
            acc += _sp_log1m(probs[m])
        end
        c_out_log_q_all[ci] = acc
        c_out_suf_log_q[ci] = suf
    end

    s0_C = Float64[s0[v] for v in C]
    a0_C = Float64[a0[v] for v in C]
    r0_C = Float64[r0[v] for v in C]
    rf_C = Float64[rf[v] for v in C]

    # Online Welford accumulators
    mean_S = zeros(Float64, Ki + 1, N); m2_S = zeros(Float64, Ki + 1, N)
    mean_I = zeros(Float64, Ki + 1, N); m2_I = zeros(Float64, Ki + 1, N)
    mean_R = zeros(Float64, Ki + 1, N); m2_R = zeros(Float64, Ki + 1, N)

    # Scratch arrays reused across replicates
    S_F = Matrix{Float64}(undef, Ki + 1, nF)
    I_F = Matrix{Float64}(undef, Ki + 1, nF)
    R_F = Matrix{Float64}(undef, Ki + 1, nF)
    log_Q_ext = Matrix{Float64}(undef, Ki + 1, nF)
    S_C_traj = Matrix{Float64}(undef, Ki + 1, nC)
    I_C_traj = Matrix{Float64}(undef, Ki + 1, nC)
    R_C_traj = Matrix{Float64}(undef, Ki + 1, nC)

    hit_all = falses(nC + nF)
    log_pres_all = zeros(Float64, nC + nF)
    s_c = Vector{Float64}(undef, nC); a_c = Vector{Float64}(undef, nC); r_c = Vector{Float64}(undef, nC)
    s_t = Vector{Float64}(undef, nC); a_t = Vector{Float64}(undef, nC); r_t = Vector{Float64}(undef, nC)
    x_c = Vector{Int8}(undef, nC); xn_c = Vector{Int8}(undef, nC)

    rng = MersenneTwister(Int(seed))

    @inbounds for rep in 1:M
        for fi in 1:nF
            log_Q_ext[1, fi] = 0.0
        end

        if cutset_mode === :forward
            copyto!(s_c, s0_C); copyto!(a_c, a0_C); copyto!(r_c, r0_C)
            for ci in 1:nC
                S_C_traj[1, ci] = s_c[ci]
                I_C_traj[1, ci] = a_c[ci]
                R_C_traj[1, ci] = r_c[ci]
            end
            for k in 1:Ki
                fill!(hit_all, false)
                fill!(log_pres_all, 0.0)
                copyto!(s_t, s_c); copyto!(a_t, a_c); copyto!(r_t, r_c)
                for cj in 1:nC
                    aj = a_c[cj]
                    aj <= 0.0 && continue
                    nbrs = c_out_nbrs[cj]
                    isempty(nbrs) && continue
                    probs = c_out_vals[cj]
                    if s_c[cj] <= 0.0 && r_c[cj] <= 0.0
                        for m in eachindex(nbrs)
                            log_pres_all[nbrs[m]] += _sp_log1m(probs[m])
                        end
                    else
                        lq_all = c_out_log_q_all[cj]
                        q_all = exp(lq_all)
                        p_any = aj * _sp_one_minus_exp(lq_all)
                        if p_any <= 0.0 || rand(rng) >= p_any
                            Z = (1.0 - aj) + aj * q_all
                            if Z > 0.0
                                invZ = 1.0 / Z
                                s_t[cj] = s_c[cj] * invZ
                                a_t[cj] = (aj * q_all) * invZ
                                r_t[cj] = r_c[cj] * invZ
                            end
                        else
                            s_t[cj] = 0.0; a_t[cj] = 1.0; r_t[cj] = 0.0
                            _sp_sample_nonempty_offers!(hit_all, nbrs, probs, c_out_suf_log_q[cj], rng)
                        end
                    end
                end
                # Update cutset nodes
                for ci in 1:nC
                    ei = hit_all[ci] ? 0.0 : exp(log_pres_all[ci])
                    one_minus_ei = hit_all[ci] ? 1.0 : _sp_one_minus_exp(log_pres_all[ci])
                    gi = rf_C[ci]
                    sn, an, rn = _sp_normalize_triple(
                        s_t[ci] * ei,
                        a_t[ci] * (1.0 - gi) + s_t[ci] * one_minus_ei,
                        r_t[ci] + a_t[ci] * gi
                    )
                    s_c[ci] = sn; a_c[ci] = an; r_c[ci] = rn
                    S_C_traj[k + 1, ci] = sn
                    I_C_traj[k + 1, ci] = an
                    R_C_traj[k + 1, ci] = rn
                end
                # Cumulative external log-survival arriving at forest nodes F
                for fi in 1:nF
                    lq_step = hit_all[nC + fi] ? -Inf : log_pres_all[nC + fi]
                    log_Q_ext[k + 1, fi] = log_Q_ext[k, fi] + lq_step
                end
            end
        else
            # :state mode: exact discrete trajectory on C, analytical C -> F log-survival in log_Q_ext
            for ci in 1:nC
                u = rand(rng)
                if u < s0_C[ci]
                    x_c[ci] = 0
                elseif u < s0_C[ci] + a0_C[ci]
                    x_c[ci] = 1
                else
                    x_c[ci] = 2
                end
                S_C_traj[1, ci] = x_c[ci] == 0 ? 1.0 : 0.0
                I_C_traj[1, ci] = x_c[ci] == 1 ? 1.0 : 0.0
                R_C_traj[1, ci] = x_c[ci] == 2 ? 1.0 : 0.0
            end
            for k in 1:Ki
                for fi in 1:nF
                    log_Q_ext[k + 1, fi] = log_Q_ext[k, fi]
                end
                for cj in 1:nC
                    x_c[cj] == 1 || continue
                    targets = cf_out_f[cj]
                    lqs = cf_out_logq[cj]
                    for m in eachindex(targets)
                        log_Q_ext[k + 1, targets[m]] += lqs[m]
                    end
                end
                for ci in 1:nC
                    xi = x_c[ci]
                    if xi == 0
                        lsurv = 0.0
                        inc = cc_in_c[ci]
                        inp = cc_in_p[ci]
                        for m in eachindex(inc)
                            if x_c[inc[m]] == 1
                                lsurv += _sp_log1m(inp[m])
                            end
                        end
                        p_inf = _sp_one_minus_exp(lsurv)
                        xn_c[ci] = (p_inf > 0.0 && rand(rng) < p_inf) ? Int8(1) : Int8(0)
                    elseif xi == 1
                        xn_c[ci] = (rf_C[ci] > 0.0 && rand(rng) < rf_C[ci]) ? Int8(2) : Int8(1)
                    else
                        xn_c[ci] = Int8(2)
                    end
                end
                copyto!(x_c, xn_c)
                for ci in 1:nC
                    S_C_traj[k + 1, ci] = x_c[ci] == 0 ? 1.0 : 0.0
                    I_C_traj[k + 1, ci] = x_c[ci] == 1 ? 1.0 : 0.0
                    R_C_traj[k + 1, ci] = x_c[ci] == 2 ? 1.0 : 0.0
                end
            end
        end

        # Run exact deterministic DMP on the forest F conditioned on log_Q_ext
        _sp_run_discrete_dmp!(S_F, I_F, R_F, s0_F, a0_F, r0_F, rf_F,
                              dir_edges_F, in_eids_F, Ki, log_Q_ext)

        # Accumulate Welford statistics into global node order
        inv_r = 1.0 / rep
        for row in 1:(Ki + 1)
            for ci in 1:nC
                v = C[ci]
                sv = S_C_traj[row, ci]; iv = I_C_traj[row, ci]; rv = R_C_traj[row, ci]
                dS = sv - mean_S[row, v]; mean_S[row, v] += dS * inv_r; m2_S[row, v] += dS * (sv - mean_S[row, v])
                dI = iv - mean_I[row, v]; mean_I[row, v] += dI * inv_r; m2_I[row, v] += dI * (iv - mean_I[row, v])
                dR = rv - mean_R[row, v]; mean_R[row, v] += dR * inv_r; m2_R[row, v] += dR * (rv - mean_R[row, v])
            end
            for fi in 1:nF
                v = F[fi]
                sv = S_F[row, fi]; iv = I_F[row, fi]; rv = R_F[row, fi]
                dS = sv - mean_S[row, v]; mean_S[row, v] += dS * inv_r; m2_S[row, v] += dS * (sv - mean_S[row, v])
                dI = iv - mean_I[row, v]; mean_I[row, v] += dI * inv_r; m2_I[row, v] += dI * (iv - mean_I[row, v])
                dR = rv - mean_R[row, v]; mean_R[row, v] += dR * inv_r; m2_R[row, v] += dR * (rv - mean_R[row, v])
            end
        end
    end

    denom = M > 1 ? Float64(M * (M - 1)) : 1.0
    se_S = M > 1 ? sqrt.(max.(m2_S, 0.0) ./ denom) : fill(NaN, Ki + 1, N)
    se_I = M > 1 ? sqrt.(max.(m2_I, 0.0) ./ denom) : fill(NaN, Ki + 1, N)
    se_R = M > 1 ? sqrt.(max.(m2_R, 0.0) ./ denom) : fill(NaN, Ki + 1, N)

    return (steps = collect(0:Ki), S = mean_S, I = mean_I, R = mean_R,
            se_S = se_S, se_I = se_I, se_R = se_R,
            cutset = C, forest = F, cutset_mode = cutset_mode,
            replicates_used = M)
end

"""
    sharkey_bias_audit(P, rec, founders, K; closure = :dmp, method = :forward,
                       replicates = 2000, seed = 1, prior = nothing)

Debiasing / closure-error diagnostic pairing a deterministic Sharkey closure
(`:dmp` or `:node`) with an unbiased Rao–Blackwellized stochastic estimator
(`:forward`, `:cutset`, or `:plain`), returning the deterministic solution,
unbiased estimate, estimated closure bias `bias_S = est.S - det.S` (and
`bias_I`, `bias_R`), standard errors, and `max_abs_bias`.
"""
function sharkey_bias_audit(P::AbstractMatrix{<:Real},
                            rec::AbstractVector{<:Real},
                            founders::AbstractVector{<:Integer},
                            K::Integer;
                            closure::Symbol = :dmp,
                            method::Symbol = :forward,
                            replicates::Integer = 2000,
                            seed::Integer = 1,
                            prior = nothing)
    det = if closure === :dmp
        sharkey_discrete_dmp(P, rec, founders, K; prior = prior)
    elseif closure === :node
        sharkey_discrete_node(P, rec, founders, K; prior = prior)
    else
        throw(ArgumentError("closure must be :dmp or :node; got :$closure."))
    end
    est = if method === :forward
        forward_sir_estimate(P, rec, founders, K; replicates = replicates, seed = seed, prior = prior)
    elseif method === :cutset
        cutset_dmp_estimate(P, rec, founders, K; replicates = replicates, seed = seed, prior = prior)
    elseif method === :plain
        plain_discrete_sir_estimate(P, rec, founders, K; replicates = replicates, seed = seed, prior = prior)
    else
        throw(ArgumentError("method must be :forward, :cutset, or :plain; got :$method."))
    end
    bias_S = est.S .- det.S
    bias_I = est.I .- det.I
    bias_R = est.R .- det.R
    max_abs_bias = max(maximum(abs, bias_S), maximum(abs, bias_I), maximum(abs, bias_R))
    return (deterministic = det, estimate = est,
            bias_S = bias_S, bias_I = bias_I, bias_R = bias_R,
            se_S = est.se_S, se_I = est.se_I, se_R = est.se_R,
            max_abs_bias = max_abs_bias)
end

"""
    sharkey_ct_bias_audit(W, γ, founders, times; closure = :pair,
                          triangle_closure = false, dt = 0.01,
                          replicates = 2000, seed = 1, prior = nothing)

Continuous-time counterpart of `sharkey_bias_audit`: pairs `sharkey_pair_ode`
or `sharkey_node_ode` against `ct_forward_sir_estimate` at `times`.
"""
function sharkey_ct_bias_audit(W::AbstractMatrix{<:Real},
                               γ::AbstractVector{<:Real},
                               founders::AbstractVector{<:Integer},
                               times::AbstractVector{<:Real};
                               closure::Symbol = :pair,
                               triangle_closure::Bool = false,
                               dt::Real = 0.01,
                               replicates::Integer = 2000,
                               seed::Integer = 1,
                               prior = nothing)
    ts = Float64.(collect(times))
    (!isempty(ts) && all(isfinite, ts) && issorted(ts) && ts[1] >= 0.0) ||
        throw(ArgumentError("times must be non-empty, finite, sorted, and >= 0."))
    tspan = (0.0, ts[end])
    det = if closure === :pair
        sharkey_pair_ode(W, γ, founders, tspan; dt = dt, saveat = ts,
                         prior = prior, triangle_closure = triangle_closure)
    elseif closure === :node
        sharkey_node_ode(W, γ, founders, tspan; dt = dt, saveat = ts, prior = prior)
    else
        throw(ArgumentError("closure must be :pair or :node; got :$closure."))
    end
    est = ct_forward_sir_estimate(W, γ, founders, ts;
                                  replicates = replicates, seed = seed, prior = prior)
    bias_S = est.S .- det.S
    bias_I = est.I .- det.I
    bias_R = est.R .- det.R
    max_abs_bias = max(maximum(abs, bias_S), maximum(abs, bias_I), maximum(abs, bias_R))
    return (deterministic = det, estimate = est,
            bias_S = bias_S, bias_I = bias_I, bias_R = bias_R,
            se_S = est.se_S, se_I = est.se_I, se_R = est.se_R,
            max_abs_bias = max_abs_bias)
end

# ---------------------------------------------------------------------------
# Prototype 3: Exact Rao–Blackwellized Particle Filter (RBPF) for
#              Individual-Level Diagnostic Surveillance
# ---------------------------------------------------------------------------

"""
    IndividualTestObs(step, node, likelihood::NTuple{3, Real})
    IndividualTestObs(step, node, positive::Bool; sensitivity = 0.9,
                      specificity = 0.99, target = :I)

Individual-level surveillance observation at discrete step `step >= 0` on node
`node ∈ 1:N` with state likelihood vector `(L_S, L_I, L_R) = Pr(y | X_node = x)`.

When constructed from a binary test result `positive::Bool`:
- `target = :I` (default, PCR/antigen test): detects active infection `I`.
- `target = :R` (serology): detects recovered/seropositive `R`.
- `target = :IR` (ever-infected assay): detects `I` or `R`.
"""
struct IndividualTestObs
    step::Int
    node::Int
    likelihood::NTuple{3, Float64}
    function IndividualTestObs(step::Integer, node::Integer, likelihood::NTuple{3, Real})
        st = Int(step)
        nd = Int(node)
        st >= 0 || throw(ArgumentError("step must be >= 0; got $step."))
        nd >= 1 || throw(ArgumentError("node must be >= 1; got $node."))
        ls, li, lr = Float64(likelihood[1]), Float64(likelihood[2]), Float64(likelihood[3])
        (isfinite(ls) && isfinite(li) && isfinite(lr) &&
         ls >= 0.0 && li >= 0.0 && lr >= 0.0) ||
            throw(ArgumentError("likelihood entries must be finite and >= 0; got $likelihood."))
        return new(st, nd, (ls, li, lr))
    end
end

function IndividualTestObs(step::Integer, node::Integer, positive::Bool;
                           sensitivity::Real = 0.9, specificity::Real = 0.99,
                           target::Symbol = :I)
    se = Float64(sensitivity)
    sp = Float64(specificity)
    (isfinite(se) && 0.0 <= se <= 1.0 && isfinite(sp) && 0.0 <= sp <= 1.0) ||
        throw(ArgumentError("sensitivity and specificity must lie in [0, 1]."))
    p_pos_tgt = se
    p_pos_non = 1.0 - sp
    p_neg_tgt = 1.0 - se
    p_neg_non = sp
    lik = if target === :I
        positive ? (p_pos_non, p_pos_tgt, p_pos_non) : (p_neg_non, p_neg_tgt, p_neg_non)
    elseif target === :R
        positive ? (p_pos_non, p_pos_non, p_pos_tgt) : (p_neg_non, p_neg_non, p_neg_tgt)
    elseif target === :IR
        positive ? (p_pos_non, p_pos_tgt, p_pos_tgt) : (p_neg_non, p_neg_tgt, p_neg_tgt)
    else
        throw(ArgumentError("target must be :I, :R, or :IR; got :$target."))
    end
    return IndividualTestObs(step, node, lik)
end

"""
    RBPFResult

Output of `rbpf_filter` or `bootstrap_sir_filter`:
- `steps::Vector{Int}` (`0:K`)
- `S, I, R::Matrix{Float64}` (`(K + 1) × N` filtered posterior marginals; `NaN` from `collapsed_at` onward if all particles attain zero likelihood)
- `log_evidence::Float64`: marginal observation log-likelihood estimate `log p̂(y_{0:K})` (`-Inf` on complete particle collapse)
- `step_log_evidence::Vector{Float64}`: per-step `log p̂(y_t | y_{0:t-1})`
- `ess::Vector{Float64}`: effective sample size at each step (before resampling)
- `resampled_steps::Vector{Int}`: steps where systematic resampling occurred
- `n_particles::Int`
- `method::Symbol` (`:rbpf` or `:bootstrap`)
- `collapsed_at::Union{Nothing, Int}`: first step where all particles attained zero likelihood (`nothing` if no collapse)
"""
struct RBPFResult
    steps::Vector{Int}
    S::Matrix{Float64}
    I::Matrix{Float64}
    R::Matrix{Float64}
    log_evidence::Float64
    step_log_evidence::Vector{Float64}
    ess::Vector{Float64}
    resampled_steps::Vector{Int}
    n_particles::Int
    method::Symbol
    collapsed_at::Union{Nothing, Int}
end

function Base.show(io::IO, res::RBPFResult)
    print(io, "RBPFResult(method=:", res.method, ", M=", res.n_particles,
          ", log_evidence=", round(res.log_evidence; digits = 4),
          ", min_ess=", round(minimum(res.ess); digits = 2))
    res.collapsed_at !== nothing && print(io, ", collapsed_at=", res.collapsed_at)
    print(io, ")")
end

function _sp_group_observations(observations::AbstractVector{IndividualTestObs},
                                N::Int, K::Int)
    by_step = [IndividualTestObs[] for _ in 0:K]
    for obs in observations
        (0 <= obs.step <= K) ||
            throw(ArgumentError("Observation step $(obs.step) out of 0:$K."))
        (1 <= obs.node <= N) ||
            throw(BoundsError(1:N, obs.node))
        push!(by_step[obs.step + 1], obs)
    end
    return by_step
end

"""
    exact_discrete_hmm_filter(P, rec, founders, K, observations;
                              prior = nothing, max_states = 20_000)

Exact brute-force `3^N` Hidden Markov Model filter for synchronous discrete-time
network SIR under individual-level `IndividualTestObs` observations. Returns
`(steps, S, I, R, log_evidence, step_log_evidence)`.
"""
function exact_discrete_hmm_filter(P::AbstractMatrix{<:Real},
                                   rec::AbstractVector{<:Real},
                                   founders::AbstractVector{<:Integer},
                                   K::Integer,
                                   observations::AbstractVector{IndividualTestObs};
                                   prior = nothing,
                                   max_states::Int = 20_000)
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    n_states = _sp_checked_pow3(N, max_states, "exact_discrete_hmm_filter")

    by_step = _sp_group_observations(observations, N, Ki)
    s0, a0, r0 = _sp_build_prior(N, founders, prior)
    adj = _sp_sparse_adj(Pf)
    pow3 = [3^(i - 1) for i in 1:N]

    p_cur = Vector{Float64}(undef, n_states)
    p_nxt = zeros(Float64, n_states)
    x = Vector{Int8}(undef, N)
    @inbounds for idx in 1:n_states
        _sp_decode_state!(x, idx, N)
        w = 1.0
        for i in 1:N
            xi = x[i]
            w *= (xi == 0 ? s0[i] : (xi == 1 ? a0[i] : r0[i]))
            w == 0.0 && break
        end
        p_cur[idx] = w
    end

    S = zeros(Float64, Ki + 1, N)
    I = zeros(Float64, Ki + 1, N)
    R = zeros(Float64, Ki + 1, N)
    step_le = zeros(Float64, Ki + 1)
    total_le = 0.0
    collapsed_at::Union{Nothing, Int} = nothing

    for k in 0:Ki
        if k > 0
            _sp_exact_discrete_step!(p_nxt, p_cur, adj.in_nbrs, adj.in_vals, rf, pow3, N)
            p_cur, p_nxt = p_nxt, p_cur
        end
        obs_k = by_step[k + 1]
        if !isempty(obs_k)
            Z = 0.0
            @inbounds for idx in 1:n_states
                prob = p_cur[idx]
                prob == 0.0 && continue
                _sp_decode_state!(x, idx, N)
                lik = 1.0
                for o in obs_k
                    xi = x[o.node]
                    lik *= o.likelihood[Int(xi) + 1]
                    lik == 0.0 && break
                end
                val = prob * lik
                p_cur[idx] = val
                Z += val
            end
            if Z <= 0.0
                collapsed_at = k
                step_le[k + 1] = -Inf
                total_le = -Inf
                for r_rem in (k + 1):(Ki + 1), i in 1:N
                    S[r_rem, i] = NaN
                    I[r_rem, i] = NaN
                    R[r_rem, i] = NaN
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
        _sp_marginalize_joint!(S, I, R, k + 1, p_cur, N)
    end

    return (steps = collect(0:Ki), S = S, I = I, R = R,
            log_evidence = total_le, step_log_evidence = step_le,
            collapsed_at = collapsed_at)
end

"""
    rbpf_filter(P, rec, founders, K, observations; n_particles = 256,
                ess_threshold = 0.5, seed = 1, prior = nothing) -> RBPFResult

Exact Rao–Blackwellized Particle Filter (RBPF) built on `ForwardSIR` for
individual-level diagnostic surveillance (`IndividualTestObs`).

Because each particle's conditional joint distribution factorizes across nodes
as `∏_i π_i^{(m)}(t)`, independent per-node test observations are assimilated
exactly in `O(1)` per observation via Bayes' rule:

```text
Z_i^{(m)} = s_i L_S + a_i L_I + r_i L_R,
π_i^{(m)} ← (s_i L_S, a_i L_I, r_i L_R) / Z_i^{(m)},
log w^{(m)} ← log w^{(m)} + ∑_i log Z_i^{(m)},
```

preserving the exact product invariant for subsequent `ForwardSIR` steps and
yielding an unbiased marginal likelihood estimator `exp(log_evidence)`.
"""
function rbpf_filter(P::AbstractMatrix{<:Real},
                     rec::AbstractVector{<:Real},
                     founders::AbstractVector{<:Integer},
                     K::Integer,
                     observations::AbstractVector{IndividualTestObs};
                     n_particles::Integer = 256,
                     ess_threshold::Real = 0.5,
                     seed::Integer = 1,
                     prior = nothing)::RBPFResult
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    M = Int(n_particles)
    M >= 1 || throw(ArgumentError("n_particles must be >= 1; got $n_particles."))
    τ = Float64(ess_threshold)
    (isfinite(τ) && 0.0 <= τ <= 1.0) ||
        throw(ArgumentError("ess_threshold must lie in [0, 1]; got $ess_threshold."))

    by_step = _sp_group_observations(observations, N, Ki)
    base = ForwardSIR(Pf, rf, founders; prior = prior)
    particles = [copy(base) for _ in 1:M]
    scratch_particles = [copy(base) for _ in 1:M]

    log_w = fill(-log(Float64(M)), M)
    w = fill(1.0 / M, M)

    S = zeros(Float64, Ki + 1, N)
    I = zeros(Float64, Ki + 1, N)
    R = zeros(Float64, Ki + 1, N)
    step_le = zeros(Float64, Ki + 1)
    ess_vec = zeros(Float64, Ki + 1)
    resampled_steps = Int[]
    total_le = 0.0
    collapsed_at::Union{Nothing, Int} = nothing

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
                collapsed_at = k
                step_le[k + 1] = -Inf
                total_le = -Inf
                fill!(w, 0.0)
                for r_rem in (k + 1):(Ki + 1)
                    ess_vec[r_rem] = 0.0
                    for i in 1:N
                        S[r_rem, i] = NaN
                        I[r_rem, i] = NaN
                        R[r_rem, i] = NaN
                    end
                end
                break
            end
            step_le[k + 1] = lse
            total_le += lse
            sum_w2 = 0.0
            @inbounds for m in 1:M
                log_w[m] -= lse
                wm = exp(log_w[m])
                w[m] = wm
                sum_w2 += wm * wm
            end
            ess_vec[k + 1] = sum_w2 > 0.0 ? (1.0 / sum_w2) : 0.0
        else
            sum_w2 = 0.0
            @inbounds for m in 1:M
                sum_w2 += w[m] * w[m]
            end
            ess_vec[k + 1] = sum_w2 > 0.0 ? (1.0 / sum_w2) : 0.0
        end

        row = k + 1
        @inbounds for m in 1:M
            wm = w[m]
            wm == 0.0 && continue
            pm = particles[m]
            for i in 1:N
                S[row, i] += wm * pm.s[i]
                I[row, i] += wm * pm.a[i]
                R[row, i] += wm * pm.r[i]
            end
        end

        if k < Ki && ess_vec[k + 1] < τ * M && ess_vec[k + 1] > 0.0
            anc = _sp_systematic_resample(w, rng)
            for m in 1:M
                _sp_copy_state!(scratch_particles[m], particles[anc[m]])
            end
            particles, scratch_particles = scratch_particles, particles
            fill!(log_w, -log(Float64(M)))
            fill!(w, 1.0 / M)
            push!(resampled_steps, k)
        end
    end

    return RBPFResult(collect(0:Ki), S, I, R, total_le, step_le, ess_vec,
                      resampled_steps, M, :rbpf, collapsed_at)
end

"""
    bootstrap_sir_filter(P, rec, founders, K, observations; n_particles = 256,
                         ess_threshold = 0.5, seed = 1, prior = nothing) -> RBPFResult

Standard bootstrap particle filter for synchronous discrete-time network SIR
(baseline comparator for `rbpf_filter` on identical `IndividualTestObs` data).
"""
function bootstrap_sir_filter(P::AbstractMatrix{<:Real},
                              rec::AbstractVector{<:Real},
                              founders::AbstractVector{<:Integer},
                              K::Integer,
                              observations::AbstractVector{IndividualTestObs};
                              n_particles::Integer = 256,
                              ess_threshold::Real = 0.5,
                              seed::Integer = 1,
                              prior = nothing)::RBPFResult
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    M = Int(n_particles)
    M >= 1 || throw(ArgumentError("n_particles must be >= 1; got $n_particles."))
    τ = Float64(ess_threshold)
    (isfinite(τ) && 0.0 <= τ <= 1.0) ||
        throw(ArgumentError("ess_threshold must lie in [0, 1]; got $ess_threshold."))

    by_step = _sp_group_observations(observations, N, Ki)
    s0, a0, _ = _sp_build_prior(N, founders, prior)
    adj = _sp_sparse_adj(Pf)

    rng = MersenneTwister(seed)
    states = Matrix{Int8}(undef, N, M)
    nxt_states = Matrix{Int8}(undef, N, M)
    @inbounds for m in 1:M, i in 1:N
        u = rand(rng)
        states[i, m] = u < s0[i] ? Int8(0) : (u < s0[i] + a0[i] ? Int8(1) : Int8(2))
    end

    log_w = fill(-log(Float64(M)), M)
    w = fill(1.0 / M, M)

    S = zeros(Float64, Ki + 1, N)
    I = zeros(Float64, Ki + 1, N)
    R = zeros(Float64, Ki + 1, N)
    step_le = zeros(Float64, Ki + 1)
    ess_vec = zeros(Float64, Ki + 1)
    resampled_steps = Int[]
    total_le = 0.0
    collapsed_at::Union{Nothing, Int} = nothing

    for k in 0:Ki
        if k > 0
            @inbounds for m in 1:M
                for i in 1:N
                    xi = states[i, m]
                    if xi == 0
                        lsurv = 0.0
                        nbrs = adj.in_nbrs[i]
                        vals = adj.in_vals[i]
                        for q in eachindex(nbrs)
                            if states[nbrs[q], m] == 1
                                lsurv += _sp_log1m(vals[q])
                            end
                        end
                        p_inf = _sp_one_minus_exp(lsurv)
                        nxt_states[i, m] = (p_inf > 0.0 && rand(rng) < p_inf) ? Int8(1) : Int8(0)
                    elseif xi == 1
                        nxt_states[i, m] = (rf[i] > 0.0 && rand(rng) < rf[i]) ? Int8(2) : Int8(1)
                    else
                        nxt_states[i, m] = Int8(2)
                    end
                end
            end
            states, nxt_states = nxt_states, states
        end

        obs_k = by_step[k + 1]
        if !isempty(obs_k)
            @inbounds for m in 1:M
                isfinite(log_w[m]) || continue
                dl = 0.0
                for o in obs_k
                    lik = o.likelihood[Int(states[o.node, m]) + 1]
                    if lik <= 0.0
                        dl = -Inf
                        break
                    end
                    dl += log(lik)
                end
                log_w[m] += dl
            end

            lse = _sp_logsumexp(log_w)
            if !isfinite(lse)
                collapsed_at = k
                step_le[k + 1] = -Inf
                total_le = -Inf
                fill!(w, 0.0)
                for r_rem in (k + 1):(Ki + 1)
                    ess_vec[r_rem] = 0.0
                    for i in 1:N
                        S[r_rem, i] = NaN
                        I[r_rem, i] = NaN
                        R[r_rem, i] = NaN
                    end
                end
                break
            end
            step_le[k + 1] = lse
            total_le += lse
            sum_w2 = 0.0
            @inbounds for m in 1:M
                log_w[m] -= lse
                wm = exp(log_w[m])
                w[m] = wm
                sum_w2 += wm * wm
            end
            ess_vec[k + 1] = sum_w2 > 0.0 ? (1.0 / sum_w2) : 0.0
        else
            sum_w2 = 0.0
            @inbounds for m in 1:M
                sum_w2 += w[m] * w[m]
            end
            ess_vec[k + 1] = sum_w2 > 0.0 ? (1.0 / sum_w2) : 0.0
        end

        row = k + 1
        @inbounds for m in 1:M
            wm = w[m]
            wm == 0.0 && continue
            for i in 1:N
                xi = states[i, m]
                if xi == 0
                    S[row, i] += wm
                elseif xi == 1
                    I[row, i] += wm
                else
                    R[row, i] += wm
                end
            end
        end

        if k < Ki && ess_vec[k + 1] < τ * M && ess_vec[k + 1] > 0.0
            anc = _sp_systematic_resample(w, rng)
            @inbounds for m in 1:M
                am = anc[m]
                for i in 1:N
                    nxt_states[i, m] = states[i, am]
                end
            end
            states, nxt_states = nxt_states, states
            fill!(log_w, -log(Float64(M)))
            fill!(w, 1.0 / M)
            push!(resampled_steps, k)
        end
    end

    return RBPFResult(collect(0:Ki), S, I, R, total_le, step_le, ess_vec,
                      resampled_steps, M, :bootstrap, collapsed_at)
end
