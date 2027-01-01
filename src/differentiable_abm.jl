# ===========================================================================
# Differentiable Continuous-Time Agent-Based Models (Sellke.Experimental)
#
# Closes the three structural boundaries of Paper 25 (E25):
#   1. Exact Unified Continuous-Time Network Saltation + Cavity-Plateau
#      Boundary-Flux Engine (handles λ_ext = 0 extinction, local droughts,
#      cyclic graphs, heterogeneous traits, and time-varying controls u ∈ R^K).
#   2. Multi-Clock Adaptive/Reactive Sellke ABM (coupled infection + testing/
#      isolation clocks with adaptive infectivity pruning, reactive count
#      triggers, and exact multi-clock saltation + boundary-flux gradients).
#   3. Large-Scale Algorithmic Accelerators:
#      - O(K_events log K_events + K) linear-time suffix-sum reverse saltation
#      - Unbiased Horvitz–Thompson mini-batch cavity-plateau SPA + zero-work
#        cavity reuse for escaped hosts
#      - Chernoff-banded log-space Sellke bridge forward + reverse adjoint
#        (O(S_0^2) at machine precision, zero factorial overflow)
# ===========================================================================

# ---------------------------------------------------------------------------
# 0. Shared Helpers: Dwell Reparameterization & Piecewise-Constant Integrals
# ---------------------------------------------------------------------------

@inline function _abm_mean(x::AbstractVector{Float64})::Float64
    return sum(x) / Float64(length(x))
end

@inline function _abm_se(x::AbstractVector{Float64})::Float64
    n = length(x)
    n <= 1 && return 0.0
    m = _abm_mean(x)
    acc = 0.0
    @inbounds for v in x
        d = v - m
        acc += d * d
    end
    return sqrt((acc / Float64(n - 1)) / Float64(n))
end

@inline function _abm_dwell_and_derivs(family::Symbol, scale_p::Float64,
                                       shape_p::Float64, u::Float64)
    uc = clamp(u, nextfloat(0.0), prevfloat(1.0))
    if family === :exponential
        e = -log1p(-uc)
        D = scale_p * e
        return (D = D, d_scale = e, d_shape = 0.0)
    elseif family === :weibull
        e = -log1p(-uc)
        inv_k = 1.0 / shape_p
        D = scale_p * (e^inv_k)
        return (D = D, d_scale = D / scale_p, d_shape = -(D * log(e)) / (shape_p * shape_p))
    elseif family === :gamma
        D = Float64(quantile(Gamma(shape_p, scale_p), uc))
        h = max(1e-6, 1e-5 * shape_p)
        Dp = Float64(quantile(Gamma(shape_p + h, scale_p), uc))
        Dm = Float64(quantile(Gamma(shape_p - h, scale_p), uc))
        return (D = D, d_scale = D / scale_p, d_shape = (Dp - Dm) / (2.0 * h))
    elseif family === :dirac
        return (D = scale_p, d_scale = 1.0, d_shape = 0.0)
    else
        throw(ArgumentError("Unsupported dwell family :$family (expected :exponential, :weibull, :gamma, or :dirac)."))
    end
end

@inline function _abm_beta_at(t_q::Float64, t_edges::Vector{Float64},
                              β_bins::Vector{Float64})::Float64
    K = length(β_bins)
    m = clamp(searchsortedlast(t_edges, t_q), 1, K)
    return β_bins[m]
end

"""
    _abm_add_bin_overlaps!(acc, a, b, coeff, t_edges)

Accumulates `coeff * length([a, b] ∩ [t_edges[m], t_edges[m+1]])` into `acc[m]`
for every bin `m` overlapping `[a, b]`, in `O(1 + #bins crossed)` time.
"""
@inline function _abm_add_bin_overlaps!(acc::Vector{Float64}, a::Float64, b::Float64,
                                        coeff::Float64, t_edges::Vector{Float64})
    (b <= a || coeff == 0.0) && return nothing
    K = length(acc)
    m_start = clamp(searchsortedlast(t_edges, a), 1, K)
    @inbounds for m in m_start:K
        lo = max(a, t_edges[m])
        hi = min(b, t_edges[m + 1])
        if hi > lo
            acc[m] += coeff * (hi - lo)
        end
        t_edges[m + 1] >= b && break
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 1. Exact Continuous-Time Heterogeneous Network Sellke ABM
#    Unified Saltation + Cavity-Plateau Boundary-Flux Master Engine
# ---------------------------------------------------------------------------

"""
    NetworkSellkeABM

Continuous-time heterogeneous networked non-Markovian Sellke agent-based model.

Fields:
- `N::Int`: number of agents.
- `out_adj::Vector{Vector{Int}}`, `out_w::Vector{Vector{Float64}}`: outgoing contact graph & weights `w_{ji} >= 0`.
- `in_adj::Vector{Vector{Int}}`, `in_w::Vector{Vector{Float64}}`: incoming contact graph & weights.
- `founders::Vector{Int}`: initial infectives infected at `t = 0`.
- `s_mult::Vector{Float64}`: positive susceptibility multipliers `s_i`.
- `i_mult::Vector{Float64}`: positive infectivity multipliers `ι_j`.
- `β0::Float64`: baseline global transmission rate multiplier.
- `t_edges::Vector{Float64}`: length `K + 1` partition of `[0, T]`.
- `u_sched::Vector{Float64}`: length `K` piecewise-constant control schedule (`β(t) = β0 * (1 - u_m)`).
- `λ_ext::Float64`: nonnegative exogenous background hazard (`0.0` permitted!).
"""
struct NetworkSellkeABM
    N::Int
    out_adj::Vector{Vector{Int}}
    out_w::Vector{Vector{Float64}}
    in_adj::Vector{Vector{Int}}
    in_w::Vector{Vector{Float64}}
    founders::Vector{Int}
    s_mult::Vector{Float64}
    i_mult::Vector{Float64}
    β0::Float64
    t_edges::Vector{Float64}
    u_sched::Vector{Float64}
    λ_ext::Float64
end

"""
    NetworkSellkeABM(adj, founders, β0, u_sched, t_edges;
                     edge_weights = nothing, s_mult = ones(length(adj)),
                     i_mult = ones(length(adj)), λ_ext = 0.0)

Construct a `NetworkSellkeABM` from outgoing adjacency list `adj`.
"""
function NetworkSellkeABM(adj::Vector{Vector{Int}}, founders::Vector{Int},
                          β0::Real, u_sched::AbstractVector{<:Real},
                          t_edges::AbstractVector{<:Real};
                          edge_weights::Union{Nothing, Vector{Vector{Float64}}} = nothing,
                          s_mult::AbstractVector{<:Real} = ones(length(adj)),
                          i_mult::AbstractVector{<:Real} = ones(length(adj)),
                          λ_ext::Real = 0.0)
    N = length(adj)
    N >= 1 || throw(ArgumentError("Graph must have at least 1 node."))
    K = length(u_sched)
    length(t_edges) == K + 1 || throw(ArgumentError("length(t_edges) must equal length(u_sched) + 1."))
    te = Float64.(t_edges)
    (te[1] == 0.0 && issorted(te) && all(i -> te[i + 1] > te[i], 1:K)) ||
        throw(ArgumentError("t_edges must strictly increase starting at 0.0."))
    us = Float64.(u_sched)
    all(u -> isfinite(u) && u <= 1.0, us) || throw(ArgumentError("u_sched entries must be <= 1.0."))
    β0f = Float64(β0); λf = Float64(λ_ext)
    (β0f >= 0.0 && λf >= 0.0) || throw(ArgumentError("β0 and λ_ext must be >= 0."))

    out_adj = [copy(a) for a in adj]
    out_w = if edge_weights === nothing
        [ones(Float64, length(a)) for a in adj]
    else
        [Float64.(w) for w in edge_weights]
    end
    in_adj = [Int[] for _ in 1:N]
    in_w = [Float64[] for _ in 1:N]
    for j in 1:N
        length(out_adj[j]) == length(out_w[j]) ||
            throw(ArgumentError("edge_weights[$j] length mismatch."))
        for (idx, nb) in enumerate(out_adj[j])
            w = out_w[j][idx]
            w >= 0.0 || throw(ArgumentError("Edge weights must be >= 0."))
            push!(in_adj[nb], j)
            push!(in_w[nb], w)
        end
    end
    sm = Float64.(s_mult); im = Float64.(i_mult)
    (length(sm) == N && length(im) == N && all(>(0.0), sm) && all(>(0.0), im)) ||
        throw(ArgumentError("s_mult and i_mult must have length N with positive entries."))
    fnd = sort(unique(founders))
    all(f -> 1 <= f <= N, fnd) || throw(ArgumentError("Founder indices out of range 1:$N."))
    return NetworkSellkeABM(N, out_adj, out_w, in_adj, in_w, fnd, sm, im, β0f, te, us, λf)
end

"""
    HazardPlateau

A flat plateau `[t_off, t_on]` of host `node`'s cavity cumulative hazard `H_i^{(-i)}(t)`
at height `height > 0` where incoming hazard rate drops from `> 0` to `0` at `t_off < T`.
If `t_on > T` (`Inf`), the plateau represents permanent local extinction through horizon `T`.
"""
struct HazardPlateau
    t_off::Float64
    t_on::Float64
    height::Float64
end

"""
    NetworkABMTrajectory

Recorded continuous-time Sellke network epidemic trajectory on `[0, T]`, including
infection/recovery times, chronological event order, final cumulative hazards `H_final`,
per-node plateaus (recorded for uninfected/clamped nodes), and summary observables `area_T`
and `final_size_T`.
"""
struct NetworkABMTrajectory
    T::Float64
    t_inf::Vector{Float64}       # Inf if uninfected on [0, T]
    t_rec::Vector{Float64}       # Inf if uninfected on [0, T]
    sec_order::Vector{Int}       # secondary infected node IDs in chronological order
    dot_H_inf::Vector{Float64}   # instantaneous dH_i/dt at infection time for sec_order[k]
    H_final::Vector{Float64}     # cumulative hazard H_i(T) for uninfected/clamped nodes
    rate_at_T::Vector{Float64}   # incoming rate dH_i/dt at T^-
    plateaus::Vector{Vector{HazardPlateau}}
    area_T::Float64
    final_size_T::Int
end

"""
    simulate_network_sellke_abm(abm, Q, D; clamped_uninfected = 0,
                                forced_node = 0, forced_time = Inf,
                                record_plateaus = false) -> NetworkABMTrajectory

Exact event-driven continuous-time simulation of `NetworkSellkeABM` on `[0, T]` with
fixed exogenous thresholds `Q` (`length N`) and infectious durations `D` (`length N`).

Special clamping modes used for exact cavity-plateau boundary-flux differentiation:
- `clamped_uninfected = i`: keeps host `i` permanently uninfected (`Q_i = +∞`) while
  tracking its exact cavity cumulative hazard `H_i^{(-i)}(t)` and all flat plateaus.
- `forced_node = i, forced_time = t_star`: clamps host `i` uninfected for `t < t_star`
  and forces host `i` to become infected at exact time `t = t_star` (zero-epsilon limit
  of `Q_i = c_i^{(r)} ± ε` across plateau `r`).
"""
function simulate_network_sellke_abm(abm::NetworkSellkeABM,
                                     Q::AbstractVector{Float64},
                                     D::AbstractVector{Float64};
                                     clamped_uninfected::Int = 0,
                                     forced_node::Int = 0,
                                     forced_time::Float64 = Inf,
                                     record_plateaus::Bool = false)::NetworkABMTrajectory
    N = abm.N
    T = abm.t_edges[end]
    K_bins = length(abm.u_sched)
    β_bins = Float64[abm.β0 * (1.0 - abm.u_sched[m]) for m in 1:K_bins]

    # State: 0 = susceptible, 1 = infectious, 2 = recovered
    state = zeros(Int8, N)
    t_inf = fill(Inf, N)
    t_rec = fill(Inf, N)
    H = zeros(Float64, N)
    # Active incoming weight sum W_act[i] and exact integer count of positive contributors
    # (prevents floating-point cancellation drift such as 1 - 0.7 - 0.3 = 5.5e-17 from
    # suppressing an extinction plateau!)
    W_act = zeros(Float64, N)
    active_cnt = zeros(Int, N)

    sec_order = Int[]
    dot_H_inf = Float64[]
    sizehint!(sec_order, N)
    sizehint!(dot_H_inf, N)

    # Track plateaus for susceptible / clamped nodes
    plateaus = [HazardPlateau[] for _ in 1:N]
    in_plateau = falses(N)
    plat_start = zeros(Float64, N)
    plat_height = zeros(Float64, N)
    ever_positive = falses(N)

    # Initialize founders at t = 0
    for f in abm.founders
        f == clamped_uninfected && continue
        if state[f] == 0
            state[f] = Int8(1)
            t_inf[f] = 0.0
            t_rec[f] = D[f]
            im_f = abm.i_mult[f]
            @inbounds for (idx, nb) in enumerate(abm.out_adj[f])
                contrib = abm.out_w[f][idx] * im_f
                if contrib > 0.0
                    W_act[nb] += contrib
                    active_cnt[nb] += 1
                end
            end
        end
    end

    # Track which susceptible nodes initially have positive hazard rate at t = 0
    if record_plateaus
        β0_init = β_bins[1]
        @inbounds for i in 1:N
            state[i] != 0 && continue
            r0 = abm.s_mult[i] * (abm.λ_ext + β0_init * W_act[i])
            if r0 > 0.0
                ever_positive[i] = true
            end
        end
    end

    t = 0.0
    bin_idx = 1
    forced_done = (forced_node == 0 || !isfinite(forced_time) || forced_time > T)
    tol_t = 1e-13

    while t < T - tol_t
        while bin_idx < K_bins && t >= abm.t_edges[bin_idx + 1] - tol_t
            bin_idx += 1
        end
        t_bin_end = bin_idx < K_bins ? min(T, abm.t_edges[bin_idx + 1]) : T
        β_cur = β_bins[bin_idx]

        # Check for forced infection right at current time t
        if !forced_done && forced_time <= t + tol_t
            i_f = forced_node
            forced_done = true
            if state[i_f] == 0
                state[i_f] = Int8(1)
                t_inf[i_f] = t
                t_rec[i_f] = t + D[i_f]
                r_f = abm.s_mult[i_f] * (abm.λ_ext + β_cur * W_act[i_f])
                push!(sec_order, i_f)
                push!(dot_H_inf, r_f)
                im_f = abm.i_mult[i_f]
                @inbounds for (idx, nb) in enumerate(abm.out_adj[i_f])
                    contrib = abm.out_w[i_f][idx] * im_f
                    if contrib > 0.0
                        W_act[nb] += contrib
                        active_cnt[nb] += 1
                    end
                end
            end
            continue
        end

        # Update plateau status at start of interval [t, t_next]
        if record_plateaus
            @inbounds for i in 1:N
                (state[i] == 0 || i == clamped_uninfected) || continue
                r_i = abm.s_mult[i] * (abm.λ_ext + β_cur * W_act[i])
                if r_i > 0.0
                    if in_plateau[i]
                        push!(plateaus[i], HazardPlateau(plat_start[i], t, plat_height[i]))
                        in_plateau[i] = false
                    end
                    ever_positive[i] = true
                elseif ever_positive[i] && !in_plateau[i] && H[i] > 0.0
                    in_plateau[i] = true
                    plat_start[i] = t
                    plat_height[i] = H[i]
                end
            end
        end

        # Find next recovery, next infection, next bin boundary, or forced_time
        t_next_rec = Inf
        rec_node = 0
        t_next_inf = Inf
        inf_node = 0
        @inbounds for i in 1:N
            st = state[i]
            if st == 1
                if t_rec[i] < t_next_rec
                    t_next_rec = t_rec[i]
                    rec_node = i
                end
            elseif st == 0
                (i == clamped_uninfected || i == forced_node) && continue
                r_i = abm.s_mult[i] * (abm.λ_ext + β_cur * W_act[i])
                if r_i > 0.0
                    rem_q = Q[i] - H[i]
                    ti = rem_q <= 0.0 ? t : (t + rem_q / r_i)
                    if ti < t_next_inf
                        t_next_inf = ti
                        inf_node = i
                    end
                end
            end
        end

        t_force_cand = forced_done ? Inf : forced_time
        t_next = min(t_bin_end, t_next_rec, t_next_inf, t_force_cand, T)
        dt = max(0.0, t_next - t)

        if dt > 0.0
            @inbounds for i in 1:N
                if state[i] == 0
                    r_i = abm.s_mult[i] * (abm.λ_ext + β_cur * W_act[i])
                    if r_i > 0.0
                        H[i] += r_i * dt
                    end
                end
            end
            t = t_next
        end
        t >= T - tol_t && break

        # Dispatch earliest event (prefer forced_time, then infection, then recovery, then bin)
        if !forced_done && t_force_cand <= t_next_inf + tol_t && t_force_cand <= t_next_rec + tol_t && t_force_cand <= t_bin_end + tol_t
            i_f = forced_node
            forced_done = true
            if state[i_f] == 0
                state[i_f] = Int8(1)
                t_inf[i_f] = t
                t_rec[i_f] = t + D[i_f]
                r_f = abm.s_mult[i_f] * (abm.λ_ext + β_cur * W_act[i_f])
                push!(sec_order, i_f)
                push!(dot_H_inf, r_f)
                im_f = abm.i_mult[i_f]
                @inbounds for (idx, nb) in enumerate(abm.out_adj[i_f])
                    contrib = abm.out_w[i_f][idx] * im_f
                    if contrib > 0.0
                        W_act[nb] += contrib
                        active_cnt[nb] += 1
                    end
                end
            end
        elseif inf_node != 0 && t_next_inf <= t_next_rec + tol_t && t_next_inf <= t_bin_end + tol_t
            state[inf_node] = Int8(1)
            t_inf[inf_node] = t
            t_rec[inf_node] = t + D[inf_node]
            r_i = abm.s_mult[inf_node] * (abm.λ_ext + β_cur * W_act[inf_node])
            push!(sec_order, inf_node)
            push!(dot_H_inf, r_i)
            im_i = abm.i_mult[inf_node]
            @inbounds for (idx, nb) in enumerate(abm.out_adj[inf_node])
                contrib = abm.out_w[inf_node][idx] * im_i
                if contrib > 0.0
                    W_act[nb] += contrib
                    active_cnt[nb] += 1
                end
            end
        elseif rec_node != 0 && t_next_rec <= t_bin_end + tol_t
            state[rec_node] = Int8(2)
            im_r = abm.i_mult[rec_node]
            @inbounds for (idx, nb) in enumerate(abm.out_adj[rec_node])
                contrib = abm.out_w[rec_node][idx] * im_r
                if contrib > 0.0
                    active_cnt[nb] = max(0, active_cnt[nb] - 1)
                    W_act[nb] = active_cnt[nb] == 0 ? 0.0 : max(0.0, W_act[nb] - contrib)
                end
            end
        else
            bin_idx = min(K_bins, bin_idx + 1)
        end
    end

    # Close any open plateaus extending to T (permanent local extinction on [0, T])
    rate_at_T = zeros(Float64, N)
    β_last = β_bins[end]
    @inbounds for i in 1:N
        if state[i] == 0
            r_end = abm.s_mult[i] * (abm.λ_ext + β_last * W_act[i])
            rate_at_T[i] = r_end
            if record_plateaus
                if in_plateau[i]
                    push!(plateaus[i], HazardPlateau(plat_start[i], Inf, plat_height[i]))
                elseif r_end == 0.0 && ever_positive[i] && H[i] > 0.0
                    # Just transitioned to 0 right before T
                    push!(plateaus[i], HazardPlateau(T, Inf, H[i]))
                end
            end
        end
    end

    # Compute exact area_T = ∫_0^T I(t) dt and final_size_T
    area_T = 0.0
    @inbounds for i in 1:N
        if isfinite(t_inf[i]) && t_inf[i] < T
            area_T += max(0.0, min(t_rec[i], T) - t_inf[i])
        end
    end

    return NetworkABMTrajectory(T, t_inf, t_rec, sec_order, dot_H_inf, H, rate_at_T,
                                plateaus, area_T, length(sec_order))
end

"""
    network_saltation_reverse_sweep(abm, traj, T_bar_init, D_bar_init,
                                    u_bar_init, β0_bar_init)

Sparse `O(K_events * d̄ * (log K + b̄))` reverse-mode saltation adjoint sweep (where `d̄` is
mean in-degree and `b̄` is mean control bins overlapped per active edge) on any recorded
`NetworkABMTrajectory`, propagating arbitrary terminal adjoints `(T_bar, D_bar, u_bar, β0_bar)`
through the lower-triangular network guard system `H_i(T_i; u, β0, D) = Q_i`.
"""
function network_saltation_reverse_sweep(abm::NetworkSellkeABM,
                                         traj::NetworkABMTrajectory,
                                         T_bar_init::Vector{Float64},
                                         D_bar_init::Vector{Float64},
                                         u_bar_init::Vector{Float64},
                                         β0_bar_init::Float64)
    N = abm.N
    K_bins = length(abm.u_sched)
    β_bins = Float64[abm.β0 * (1.0 - abm.u_sched[m]) for m in 1:K_bins]
    t_edges = abm.t_edges

    T_bar = copy(T_bar_init)
    D_bar = copy(D_bar_init)
    u_bar = copy(u_bar_init)
    β0_bar = β0_bar_init

    is_founder = falses(N)
    for f in abm.founders
        is_founder[f] = true
    end

    n_sec = length(traj.sec_order)
    @inbounds for k in n_sec:-1:1
        i = traj.sec_order[k]
        tb = T_bar[i]
        tb == 0.0 && continue
        dh = traj.dot_H_inf[k]
        dh > 0.0 || continue
        μ_k = -tb / dh
        Ti = traj.t_inf[i]
        si = abm.s_mult[i]

        # Loop ONLY over incoming neighbors j ∈ N_in(i) (sparse O(d̄)!)
        in_nodes = abm.in_adj[i]
        in_ws = abm.in_w[i]
        for idx in eachindex(in_nodes)
            j = in_nodes[idx]
            Tj = traj.t_inf[j]
            (isfinite(Tj) && Tj < Ti) || continue
            Rj = traj.t_rec[j]
            w_eff = si * in_ws[idx] * abm.i_mult[j]
            w_eff == 0.0 && continue

            end_t = min(Rj, Ti)
            # ∂H_i / ∂u_m = -w_eff * β0 * length([Tj, end_t] ∩ bin_m)
            _abm_add_bin_overlaps!(u_bar, Tj, end_t, -μ_k * w_eff * abm.β0, t_edges)
            # ∂H_i / ∂β0 = w_eff * ∫_{Tj}^{end_t} (1 - u(s)) ds (valid even at β0 == 0!)
            m_lo = clamp(searchsortedlast(t_edges, Tj), 1, K_bins)
            int_1mu = 0.0
            for m in m_lo:K_bins
                lo = max(Tj, t_edges[m])
                hi = min(end_t, t_edges[m + 1])
                if hi > lo
                    int_1mu += (1.0 - abm.u_sched[m]) * (hi - lo)
                end
                t_edges[m + 1] >= end_t && break
            end
            β0_bar += μ_k * w_eff * int_1mu

            # ∂H_i / ∂T_j (only if j is secondary, not founder) and ∂H_i / ∂D_j
            β_Rj = Rj < Ti ? _abm_beta_at(Rj, t_edges, β_bins) : 0.0
            if !is_founder[j]
                β_Tj = _abm_beta_at(Tj, t_edges, β_bins)
                T_bar[j] += μ_k * w_eff * (β_Rj - β_Tj)
            end
            if Rj < Ti
                D_bar[j] += μ_k * w_eff * β_Rj
            end
        end
    end

    return (grad_u = u_bar, grad_β0 = β0_bar, grad_D = D_bar)
end

"""
    _plateau_height_grad(abm, cav_traj, node, t_cut, is_horizon)

Computes the exact total gradient `(grad_u, grad_β0, grad_D)` of host `node`'s cavity
cumulative hazard `H_node^{(-node)}(t_cut)` (at plateau end `t_off` or horizon `T`),
including BOTH direct integral derivatives AND indirect cavity saltation shifts of
earlier infection times `T_j^{(-node)}`!
"""
function _plateau_height_grad(abm::NetworkSellkeABM, cav_traj::NetworkABMTrajectory,
                              node::Int, t_cut::Float64, is_horizon::Bool)
    N = abm.N
    K_bins = length(abm.u_sched)
    β_bins = Float64[abm.β0 * (1.0 - abm.u_sched[m]) for m in 1:K_bins]
    t_edges = abm.t_edges

    T_bar = zeros(Float64, N)
    D_bar = zeros(Float64, N)
    u_bar = zeros(Float64, K_bins)
    β0_bar = 0.0

    is_founder = falses(N)
    for f in abm.founders
        is_founder[f] = true
    end

    si = abm.s_mult[node]
    in_nodes = abm.in_adj[node]
    in_ws = abm.in_w[node]
    tol_t = 1e-12

    @inbounds for idx in eachindex(in_nodes)
        j = in_nodes[idx]
        Tj = cav_traj.t_inf[j]
        (isfinite(Tj) && Tj < t_cut - tol_t) || continue
        Rj = cav_traj.t_rec[j]
        w_eff = si * in_ws[idx] * abm.i_mult[j]
        w_eff == 0.0 && continue

        end_t = min(Rj, t_cut)
        _abm_add_bin_overlaps!(u_bar, Tj, end_t, -w_eff * abm.β0, t_edges)
        m_lo = clamp(searchsortedlast(t_edges, Tj), 1, K_bins)
        int_1mu = 0.0
        for m in m_lo:K_bins
            lo = max(Tj, t_edges[m])
            hi = min(end_t, t_edges[m + 1])
            if hi > lo
                int_1mu += (1.0 - abm.u_sched[m]) * (hi - lo)
            end
            t_edges[m + 1] >= end_t && break
        end
        β0_bar += w_eff * int_1mu

        # If Rj <= t_cut at a recovery-induced plateau (or Rj < t_cut at a fixed horizon/bin cut),
        # the upper integration limit is the moving recovery time Rj = Tj + Dj; otherwise it is fixed!
        rec_inside = is_horizon ? (Rj < t_cut - tol_t) : (Rj <= t_cut + tol_t)
        β_Rj = rec_inside ? _abm_beta_at(max(0.0, Rj - 1e-13), t_edges, β_bins) : 0.0
        if !is_founder[j]
            β_Tj = _abm_beta_at(Tj, t_edges, β_bins)
            T_bar[j] += w_eff * (β_Rj - β_Tj)
        end
        if rec_inside
            D_bar[j] += w_eff * β_Rj
        end
    end

    # Backpropagate indirect cavity infection-time sensitivities in ONE sparse sweep!
    return network_saltation_reverse_sweep(abm, cav_traj, T_bar, D_bar, u_bar, β0_bar)
end

"""
    network_saltation_plateau_gradient(abm, family, scale_p, shape_p;
                                       objective = :area_T, n_samples = 400,
                                       batch_size = nothing, seed = 1)

Exact unified continuous-time network gradient estimator combining:
  (1) 1-pass sparse network saltation IPA (`∇^{salt} f`), AND
  (2) Exact cavity-plateau boundary-flux SPA across all hazard plateaus `P_i^{(-i)}`
      (extinction + local droughts, plus horizon facet for `:final_size_T`).

Works with ZERO bias even when `λ_ext = 0.0`, on arbitrary cyclic directed/undirected
graphs, time-varying control schedules `u ∈ R^K`, and non-exponential/Dirac dwells!
Supports unbiased Horvitz–Thompson mini-batching via `batch_size = B` (`B <= S_0`)
and zero-work cavity reuse for hosts that escaped infection in the base trajectory.
"""
function network_saltation_plateau_gradient(abm::NetworkSellkeABM,
                                            family::Symbol, scale_p::Real, shape_p::Real;
                                            objective::Symbol = :area_T,
                                            n_samples::Int = 400,
                                            batch_size::Union{Nothing, Int} = nothing,
                                            seed::Int = 1)
    (objective === :area_T || objective === :final_size_T) ||
        throw(ArgumentError("objective must be :area_T or :final_size_T."))
    # Two-sided exact differentiation requires strictly positive transmission rates on all bins
    # (u_m == 1.0 or β0 == 0 with λ_ext == 0 creates a one-sided activation integral over zero-rate intervals).
    (abm.β0 > 0.0 || abm.λ_ext > 0.0) ||
        throw(DomainError(abm.β0, "Requires β0 > 0 (or λ_ext > 0) for two-sided saltation/plateau gradients."))
    all(u -> u < 1.0, abm.u_sched) ||
        throw(DomainError(abm.u_sched, "Requires u_sched[m] < 1.0 on all bins for two-sided gradients (u_m == 1.0 has a one-sided activation derivative inside the locked bin)."))
    N = abm.N
    T = abm.t_edges[end]
    K_bins = length(abm.u_sched)
    sc_f = Float64(scale_p); sh_f = Float64(shape_p)

    fset = Set(abm.founders)
    sus_nodes = Int[i for i in 1:N if !(i in fset)]
    S0 = length(sus_nodes)
    use_mb = batch_size !== nothing && S0 > 0 && batch_size < S0
    B = S0 == 0 ? 0 : (use_mb ? batch_size : S0)
    (S0 == 0 || (B >= 1 && B <= S0)) || throw(ArgumentError("batch_size must lie in 1:$S0."))
    ht_weight = S0 == 0 ? 0.0 : Float64(S0) / Float64(B)

    rng = Random.Xoshiro(UInt64(seed) ⊻ 0x9e3779b97f4a7c15)

    vals = Vector{Float64}(undef, n_samples)
    g_u_mat = zeros(Float64, K_bins, n_samples)
    g_β0_vec = zeros(Float64, n_samples)
    g_sc_vec = zeros(Float64, n_samples)
    g_sh_vec = zeros(Float64, n_samples)

    # Also track IPA-only vs boundary-flux components for diagnostics
    ipa_u_mat = zeros(Float64, K_bins, n_samples)
    flux_u_mat = zeros(Float64, K_bins, n_samples)

    Q = Vector{Float64}(undef, N)
    D = Vector{Float64}(undef, N)
    dD_sc = Vector{Float64}(undef, N)
    dD_sh = Vector{Float64}(undef, N)
    perm_buf = collect(1:S0)

    for s in 1:n_samples
        @inbounds for i in 1:N
            Q[i] = -log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0)))
            r = _abm_dwell_and_derivs(family, sc_f, sh_f, rand(rng))
            D[i] = r.D; dD_sc[i] = r.d_scale; dD_sh[i] = r.d_shape
        end

        # 1. Base continuous-time trajectory (recording plateaus for escaped hosts!)
        base = simulate_network_sellke_abm(abm, Q, D; record_plateaus = true)
        vals[s] = objective === :area_T ? base.area_T : Float64(base.final_size_T)

        # 2. Sparse 1-pass saltation IPA contribution (zero for discrete :final_size_T)
        if objective === :area_T
            T_bar0 = zeros(Float64, N)
            D_bar0 = zeros(Float64, N)
            @inbounds for i in 1:N
                if isfinite(base.t_inf[i]) && base.t_inf[i] < T
                    if base.t_rec[i] > T && !(i in fset)
                        T_bar0[i] = -1.0
                    elseif base.t_rec[i] < T
                        D_bar0[i] = 1.0
                    end
                end
            end
            ipa = network_saltation_reverse_sweep(abm, base, T_bar0, D_bar0, zeros(Float64, K_bins), 0.0)
            @inbounds for m in 1:K_bins
                ipa_u_mat[m, s] = ipa.grad_u[m]
                g_u_mat[m, s] += ipa.grad_u[m]
            end
            g_β0_vec[s] += ipa.grad_β0
            g_sc_vec[s] += dot(ipa.grad_D, dD_sc)
            g_sh_vec[s] += dot(ipa.grad_D, dD_sh)
        end

        # 3. Exact cavity-plateau boundary-flux contribution (full or unbiased mini-batch)
        selected_indices = if use_mb
            Random.shuffle!(rng, perm_buf)
            view(perm_buf, 1:B)
        else
            1:S0
        end

        for idx_pos in selected_indices
            i = sus_nodes[idx_pos]
            # Zero-work cavity reuse: if host i escaped in `base`, X^{(-i)} == base!
            cav = if !isfinite(base.t_inf[i])
                base
            else
                simulate_network_sellke_abm(abm, Q, D; clamped_uninfected = i, record_plateaus = true)
            end

            # 3a. Sum across all flat hazard plateaus P_i^{(-i)} (extinction + local droughts)
            for plat in cav.plateaus[i]
                plat.height > 0.0 || continue
                # Left limit r^-: host i forced infected at exact t_off
                traj_minus = simulate_network_sellke_abm(abm, Q, D; forced_node = i, forced_time = plat.t_off)
                f_minus = objective === :area_T ? traj_minus.area_T : Float64(traj_minus.final_size_T)
                # Right limit r^+: if t_on > T (permanent extinction), X^{(i,r^+)} == cav!
                f_plus = if !isfinite(plat.t_on) || plat.t_on >= T - 1e-12
                    objective === :area_T ? cav.area_T : Float64(cav.final_size_T)
                else
                    traj_plus = simulate_network_sellke_abm(abm, Q, D; forced_node = i, forced_time = plat.t_on)
                    objective === :area_T ? traj_plus.area_T : Float64(traj_plus.final_size_T)
                end
                Δf = f_minus - f_plus
                Δf == 0.0 && continue

                w_flux = ht_weight * Δf * exp(-plat.height)
                gc = _plateau_height_grad(abm, cav, i, plat.t_off, false)
                @inbounds for m in 1:K_bins
                    df_m = w_flux * gc.grad_u[m]
                    flux_u_mat[m, s] += df_m
                    g_u_mat[m, s] += df_m
                end
                g_β0_vec[s] += w_flux * gc.grad_β0
                g_sc_vec[s] += w_flux * dot(gc.grad_D, dD_sc)
                g_sh_vec[s] += w_flux * dot(gc.grad_D, dD_sh)
            end

            # 3b. Horizon crossing facet H_i^{(-i)}(T) for horizon-discontinuous :final_size_T
            if objective === :final_size_T && cav.rate_at_T[i] > 0.0 && cav.H_final[i] > 0.0
                # Infecting host i right at T^- adds exactly +1 to final_size_T (zero onward time!)
                w_flux = ht_weight * exp(-cav.H_final[i])
                gc = _plateau_height_grad(abm, cav, i, T, true)
                @inbounds for m in 1:K_bins
                    df_m = w_flux * gc.grad_u[m]
                    flux_u_mat[m, s] += df_m
                    g_u_mat[m, s] += df_m
                end
                g_β0_vec[s] += w_flux * gc.grad_β0
                g_sc_vec[s] += w_flux * dot(gc.grad_D, dD_sc)
                g_sh_vec[s] += w_flux * dot(gc.grad_D, dD_sh)
            end
        end
    end

    grad_u = Float64[_abm_mean(view(g_u_mat, m, :)) for m in 1:K_bins]
    grad_u_se = Float64[_abm_se(view(g_u_mat, m, :)) for m in 1:K_bins]
    ipa_u = Float64[_abm_mean(view(ipa_u_mat, m, :)) for m in 1:K_bins]
    flux_u = Float64[_abm_mean(view(flux_u_mat, m, :)) for m in 1:K_bins]

    return (
        val_mean = _abm_mean(vals), val_se = _abm_se(vals),
        grad_u = grad_u, grad_u_se = grad_u_se,
        ipa_u = ipa_u, flux_u = flux_u,
        grad_β0 = _abm_mean(g_β0_vec), grad_β0_se = _abm_se(g_β0_vec),
        grad_scale = _abm_mean(g_sc_vec), grad_scale_se = _abm_se(g_sc_vec),
        grad_shape = _abm_mean(g_sh_vec), grad_shape_se = _abm_se(g_sh_vec),
    )
end

# ---------------------------------------------------------------------------
# 2. Multi-Clock Adaptive Sellke ABM (Infection + Testing/Isolation Clocks)
#    Exact Multi-Clock Saltation + Boundary-Flux Gradients w.r.t. (β, u, η_iso)
# ---------------------------------------------------------------------------

"""
    MultiClockIsolationABM

Multi-clock adaptive continuous-time Sellke ABM where each host `i` carries TWO
independent exogenous Sellke thresholds:
1. Infection clock `Q_i^{inf} ~ Exp(1)` driven by incoming active un-isolated/isolated contacts;
2. Testing/isolation clock `Q_i^{iso} ~ Exp(1)` driven by constant isolation rate `η_iso >= 0`
   while host `i` is infectious, adaptively pruning host `i`'s onward infectivity from
   `ι_i` down to `γ_iso * ι_i` (`γ_iso = 0` = full contact removal upon isolation).
"""
struct MultiClockIsolationABM
    net::NetworkSellkeABM
    η_iso::Float64
    γ_iso::Float64
    function MultiClockIsolationABM(net::NetworkSellkeABM, η_iso::Real; γ_iso::Real = 0.0)
        ef = Float64(η_iso); gf = Float64(γ_iso)
        (ef >= 0.0 && 0.0 <= gf <= 1.0) ||
            throw(ArgumentError("Requires η_iso >= 0 and 0 <= γ_iso <= 1."))
        return new(net, ef, gf)
    end
end

struct MultiClockTrajectory
    T::Float64
    t_inf::Vector{Float64}
    t_iso::Vector{Float64}       # Inf if never isolated before min(t_rec, T)
    t_rec::Vector{Float64}
    sec_order::Vector{Int}
    dot_H_inf::Vector{Float64}
    plateaus_inf::Vector{Vector{HazardPlateau}}
    area_uniso_T::Float64        # ∫_0^T I_uniso(t) dt (active community infectious person-days)
    area_total_T::Float64        # ∫_0^T I_total(t) dt
    n_isolated_T::Int            # discrete count of hosts isolated on [0, T]
    final_size_T::Int
end

"""
    simulate_multiclock_isolation_abm(abm, Q_inf, Q_iso, D; ...) -> MultiClockTrajectory

Exact event-driven simulation of coupled infection + testing/isolation clocks on `[0, T]`.
"""
function simulate_multiclock_isolation_abm(abm::MultiClockIsolationABM,
                                           Q_inf::AbstractVector{Float64},
                                           Q_iso::AbstractVector{Float64},
                                           D::AbstractVector{Float64};
                                           clamped_uninfected::Int = 0,
                                           forced_node::Int = 0,
                                           forced_time::Float64 = Inf,
                                           record_plateaus::Bool = false)::MultiClockTrajectory
    net = abm.net
    N = net.N
    T = net.t_edges[end]
    K_bins = length(net.u_sched)
    β_bins = Float64[net.β0 * (1.0 - net.u_sched[m]) for m in 1:K_bins]
    η = abm.η_iso
    γ_iso = abm.γ_iso

    # state: 0 = S, 1 = I_uniso, 2 = I_iso, 3 = R
    state = zeros(Int8, N)
    t_inf = fill(Inf, N)
    t_iso = fill(Inf, N)
    t_rec = fill(Inf, N)
    H_inf = zeros(Float64, N)
    W_act = zeros(Float64, N)
    active_cnt = zeros(Int, N)

    sec_order = Int[]
    dot_H_inf = Float64[]
    plateaus = [HazardPlateau[] for _ in 1:N]
    in_plateau = falses(N)
    plat_start = zeros(Float64, N)
    plat_height = zeros(Float64, N)
    ever_positive = falses(N)

    @inline function _infect_node!(i::Int, t_now::Float64, is_sec::Bool, rate_now::Float64)
        state[i] = Int8(1)
        t_inf[i] = t_now
        t_rec[i] = t_now + D[i]
        # Exact analytical isolation time under constant hazard η_iso > 0 (Inf if >= min(t_rec, T))!
        if η > 0.0
            ti_iso = t_now + Q_iso[i] / η
            t_iso[i] = ti_iso < min(t_rec[i], T) ? ti_iso : Inf
        end
        if is_sec
            push!(sec_order, i)
            push!(dot_H_inf, rate_now)
        end
        im_i = net.i_mult[i]
        @inbounds for (idx, nb) in enumerate(net.out_adj[i])
            contrib = net.out_w[i][idx] * im_i
            if contrib > 0.0
                W_act[nb] += contrib
                active_cnt[nb] += 1
            end
        end
    end

    for f in net.founders
        f == clamped_uninfected && continue
        state[f] == 0 && _infect_node!(f, 0.0, false, 0.0)
    end

    if record_plateaus
        β0_init = β_bins[1]
        @inbounds for i in 1:N
            state[i] != 0 && continue
            if net.s_mult[i] * (net.λ_ext + β0_init * W_act[i]) > 0.0
                ever_positive[i] = true
            end
        end
    end

    t = 0.0
    bin_idx = 1
    forced_done = (forced_node == 0 || !isfinite(forced_time) || forced_time > T)
    tol_t = 1e-13

    while t < T - tol_t
        while bin_idx < K_bins && t >= net.t_edges[bin_idx + 1] - tol_t
            bin_idx += 1
        end
        t_bin_end = bin_idx < K_bins ? min(T, net.t_edges[bin_idx + 1]) : T
        β_cur = β_bins[bin_idx]

        if !forced_done && forced_time <= t + tol_t
            i_f = forced_node
            forced_done = true
            if state[i_f] == 0
                r_f = net.s_mult[i_f] * (net.λ_ext + β_cur * W_act[i_f])
                _infect_node!(i_f, t, true, r_f)
            end
            continue
        end

        if record_plateaus
            @inbounds for i in 1:N
                (state[i] == 0 || i == clamped_uninfected) || continue
                r_i = net.s_mult[i] * (net.λ_ext + β_cur * W_act[i])
                if r_i > 0.0
                    if in_plateau[i]
                        push!(plateaus[i], HazardPlateau(plat_start[i], t, plat_height[i]))
                        in_plateau[i] = false
                    end
                    ever_positive[i] = true
                elseif ever_positive[i] && !in_plateau[i] && H_inf[i] > 0.0
                    in_plateau[i] = true
                    plat_start[i] = t
                    plat_height[i] = H_inf[i]
                end
            end
        end

        t_next_rec = Inf; rec_node = 0
        t_next_iso = Inf; iso_node = 0
        t_next_inf = Inf; inf_node = 0

        @inbounds for i in 1:N
            st = state[i]
            if st == 1
                if t_iso[i] < t_next_iso
                    t_next_iso = t_iso[i]; iso_node = i
                end
                if t_rec[i] < t_next_rec
                    t_next_rec = t_rec[i]; rec_node = i
                end
            elseif st == 2
                if t_rec[i] < t_next_rec
                    t_next_rec = t_rec[i]; rec_node = i
                end
            elseif st == 0
                (i == clamped_uninfected || i == forced_node) && continue
                r_i = net.s_mult[i] * (net.λ_ext + β_cur * W_act[i])
                if r_i > 0.0
                    rem_q = Q_inf[i] - H_inf[i]
                    ti = rem_q <= 0.0 ? t : (t + rem_q / r_i)
                    if ti < t_next_inf
                        t_next_inf = ti; inf_node = i
                    end
                end
            end
        end

        t_force_cand = forced_done ? Inf : forced_time
        t_next = min(t_bin_end, t_next_rec, t_next_iso, t_next_inf, t_force_cand, T)
        dt = max(0.0, t_next - t)
        if dt > 0.0
            @inbounds for i in 1:N
                if state[i] == 0
                    r_i = net.s_mult[i] * (net.λ_ext + β_cur * W_act[i])
                    if r_i > 0.0
                        H_inf[i] += r_i * dt
                    end
                end
            end
            t = t_next
        end
        t >= T - tol_t && break

        if !forced_done && t_force_cand <= min(t_next_inf, t_next_iso, t_next_rec, t_bin_end) + tol_t
            i_f = forced_node
            forced_done = true
            if state[i_f] == 0
                r_f = net.s_mult[i_f] * (net.λ_ext + β_cur * W_act[i_f])
                _infect_node!(i_f, t, true, r_f)
            end
        elseif inf_node != 0 && t_next_inf <= min(t_next_iso, t_next_rec, t_bin_end) + tol_t
            r_i = net.s_mult[inf_node] * (net.λ_ext + β_cur * W_act[inf_node])
            _infect_node!(inf_node, t, true, r_i)
        elseif iso_node != 0 && t_next_iso <= min(t_next_rec, t_bin_end) + tol_t
            state[iso_node] = Int8(2)
            # Prune onward infectivity from ι_i down to γ_iso * ι_i; if γ_iso == 0, decrement active_cnt!
            drop = (1.0 - γ_iso) * net.i_mult[iso_node]
            @inbounds for (idx, nb) in enumerate(net.out_adj[iso_node])
                w_edge = net.out_w[iso_node][idx]
                if w_edge > 0.0 && net.i_mult[iso_node] > 0.0
                    if γ_iso == 0.0
                        active_cnt[nb] = max(0, active_cnt[nb] - 1)
                        W_act[nb] = active_cnt[nb] == 0 ? 0.0 : max(0.0, W_act[nb] - w_edge * drop)
                    else
                        W_act[nb] = max(0.0, W_act[nb] - w_edge * drop)
                    end
                end
            end
        elseif rec_node != 0 && t_next_rec <= t_bin_end + tol_t
            was_uniso = (state[rec_node] == 1)
            mult_rem = was_uniso ? net.i_mult[rec_node] : (γ_iso * net.i_mult[rec_node])
            state[rec_node] = Int8(3)
            @inbounds for (idx, nb) in enumerate(net.out_adj[rec_node])
                w_edge = net.out_w[rec_node][idx]
                if w_edge > 0.0 && net.i_mult[rec_node] > 0.0
                    if was_uniso || γ_iso > 0.0
                        active_cnt[nb] = max(0, active_cnt[nb] - 1)
                        W_act[nb] = active_cnt[nb] == 0 ? 0.0 : max(0.0, W_act[nb] - w_edge * mult_rem)
                    end
                end
            end
        else
            bin_idx = min(K_bins, bin_idx + 1)
        end
    end

    # Close open plateaus at T
    β_last = β_bins[end]
    if record_plateaus
        @inbounds for i in 1:N
            if state[i] == 0
                r_end = net.s_mult[i] * (net.λ_ext + β_last * W_act[i])
                if in_plateau[i]
                    push!(plateaus[i], HazardPlateau(plat_start[i], Inf, plat_height[i]))
                elseif r_end == 0.0 && ever_positive[i] && H_inf[i] > 0.0
                    push!(plateaus[i], HazardPlateau(T, Inf, H_inf[i]))
                end
            end
        end
    end

    area_uniso = 0.0
    area_tot = 0.0
    n_iso = 0
    @inbounds for i in 1:N
        if isfinite(t_inf[i]) && t_inf[i] < T
            end_tot = min(t_rec[i], T)
            area_tot += max(0.0, end_tot - t_inf[i])
            if isfinite(t_iso[i]) && t_iso[i] < end_tot
                area_uniso += max(0.0, t_iso[i] - t_inf[i])
                n_iso += 1
            else
                area_uniso += max(0.0, end_tot - t_inf[i])
            end
        end
    end
    return MultiClockTrajectory(T, t_inf, t_iso, t_rec, sec_order, dot_H_inf, plateaus,
                                area_uniso, area_tot, n_iso, length(sec_order))
end

"""
    _multiclock_reverse_sweep(abm, traj, Q_iso, T_bar_init, u_bar_init, η_bar_init)

Exact sparse reverse-mode saltation sweep across coupled infection times `T_j` and
isolation times `T_j^{iso} = T_j + Q_j^{iso} / η_iso` (`dT_j^{iso} = dT_j - (Q_j^{iso}/η^2) dη`).
"""
function _multiclock_reverse_sweep(abm::MultiClockIsolationABM,
                                   traj::MultiClockTrajectory,
                                   Q_iso::AbstractVector{Float64},
                                   T_bar_init::Vector{Float64},
                                   u_bar_init::Vector{Float64},
                                   η_bar_init::Float64)
    net = abm.net
    N = net.N
    K_bins = length(net.u_sched)
    β_bins = Float64[net.β0 * (1.0 - net.u_sched[m]) for m in 1:K_bins]
    t_edges = net.t_edges
    η = abm.η_iso
    γ_iso = abm.γ_iso

    T_bar = copy(T_bar_init)
    u_bar = copy(u_bar_init)
    η_bar = η_bar_init

    is_founder = falses(N)
    for f in net.founders
        is_founder[f] = true
    end

    n_sec = length(traj.sec_order)
    @inbounds for k in n_sec:-1:1
        i = traj.sec_order[k]
        tb = T_bar[i]
        tb == 0.0 && continue
        dh = traj.dot_H_inf[k]
        dh > 0.0 || continue
        μ_k = -tb / dh
        Ti = traj.t_inf[i]
        si = net.s_mult[i]

        in_nodes = net.in_adj[i]
        in_ws = net.in_w[i]
        for idx in eachindex(in_nodes)
            j = in_nodes[idx]
            Tj = traj.t_inf[j]
            (isfinite(Tj) && Tj < Ti) || continue
            Rj = traj.t_rec[j]
            Tiso = traj.t_iso[j]
            w_eff = si * in_ws[idx] * net.i_mult[j]
            w_eff == 0.0 && continue

            # Effective hazard integral from j to i up to Ti:
            # 1) un-isolated segment [Tj, min(Tiso, Rj, Ti)] with multiplier 1.0
            # 2) isolated segment    [min(Tiso, Rj, Ti), min(Rj, Ti)] with multiplier γ_iso
            t_mid = min(Tiso, Rj, Ti)
            t_end = min(Rj, Ti)
            _abm_add_bin_overlaps!(u_bar, Tj, t_mid, -μ_k * w_eff * net.β0, t_edges)
            if γ_iso > 0.0 && t_end > t_mid
                _abm_add_bin_overlaps!(u_bar, t_mid, t_end, -μ_k * w_eff * γ_iso * net.β0, t_edges)
            end

            # Sensitivity of hazard integral w.r.t. Tj and Tiso (where dTiso = dTj - (Q_iso/η^2) dη):
            iso_before_Ti = isfinite(Tiso) && Tiso < min(Rj, Ti)
            rec_before_Ti = Rj < Ti
            β_Tj = _abm_beta_at(Tj, t_edges, β_bins)
            β_Tiso = iso_before_Ti ? _abm_beta_at(Tiso, t_edges, β_bins) : 0.0
            β_Rj = rec_before_Ti ? _abm_beta_at(Rj, t_edges, β_bins) : 0.0

            # ∂H_i / ∂Tiso = w_eff * (1 - γ_iso) * β(Tiso) if Tiso < min(Rj, Ti)
            if iso_before_Ti && η > 0.0
                dH_dTiso = w_eff * (1.0 - γ_iso) * β_Tiso
                dTiso_dη = -Q_iso[j] / (η * η)
                η_bar += μ_k * dH_dTiso * dTiso_dη
            end

            # Total ∂H_i / ∂Tj (via lower limit Tj, isolation time Tiso = Tj + Q_iso/η, and recovery Rj = Tj + D_j)
            if !is_founder[j]
                dH_dTj = -w_eff * β_Tj
                if iso_before_Ti
                    dH_dTj += w_eff * (1.0 - γ_iso) * β_Tiso
                end
                if rec_before_Ti
                    mult_end = (isfinite(Tiso) && Tiso < Rj) ? γ_iso : 1.0
                    dH_dTj += w_eff * mult_end * β_Rj
                end
                T_bar[j] += μ_k * dH_dTj
            end
        end
    end

    return (grad_u = u_bar, grad_η = η_bar)
end

function _multiclock_plateau_grad(abm::MultiClockIsolationABM, cav::MultiClockTrajectory,
                                  Q_iso::AbstractVector{Float64}, node::Int, t_cut::Float64)
    net = abm.net
    N = net.N
    K_bins = length(net.u_sched)
    β_bins = Float64[net.β0 * (1.0 - net.u_sched[m]) for m in 1:K_bins]
    t_edges = net.t_edges
    η = abm.η_iso
    γ_iso = abm.γ_iso

    T_bar = zeros(Float64, N)
    u_bar = zeros(Float64, K_bins)
    η_bar = 0.0

    is_founder = falses(N)
    for f in net.founders
        is_founder[f] = true
    end

    si = net.s_mult[node]
    tol_t = 1e-12
    @inbounds for (idx, j) in enumerate(net.in_adj[node])
        Tj = cav.t_inf[j]
        (isfinite(Tj) && Tj < t_cut - tol_t) || continue
        Rj = cav.t_rec[j]
        Tiso = cav.t_iso[j]
        w_eff = si * net.in_w[node][idx] * net.i_mult[j]
        w_eff == 0.0 && continue

        # Integrate contributor j up to min(Rj, t_cut) (handles both recovery/isolation plateaus
        # and fixed 100%-lockdown bin boundaries where u_m == 1.0 cuts β(t) to 0 while j is active!)
        t_mid = min(Tiso, Rj, t_cut)
        t_end = min(Rj, t_cut)
        _abm_add_bin_overlaps!(u_bar, Tj, t_mid, -w_eff * net.β0, t_edges)
        if γ_iso > 0.0 && t_end > t_mid
            _abm_add_bin_overlaps!(u_bar, t_mid, t_end, -w_eff * γ_iso * net.β0, t_edges)
        end

        iso_active = isfinite(Tiso) && Tiso < Rj && Tiso <= t_cut + tol_t
        rec_active = Rj <= t_cut + tol_t
        β_Tj = _abm_beta_at(Tj, t_edges, β_bins)
        β_Tiso = iso_active ? _abm_beta_at(max(0.0, Tiso - 1e-13), t_edges, β_bins) : 0.0
        β_Rj = rec_active ? _abm_beta_at(max(0.0, Rj - 1e-13), t_edges, β_bins) : 0.0

        if iso_active && η > 0.0
            η_bar += w_eff * (1.0 - γ_iso) * β_Tiso * (-Q_iso[j] / (η * η))
        end
        if !is_founder[j]
            dH_dTj = -w_eff * β_Tj
            if iso_active
                dH_dTj += w_eff * (1.0 - γ_iso) * β_Tiso
            end
            if rec_active
                mult_end = (isfinite(Tiso) && Tiso < Rj) ? γ_iso : 1.0
                dH_dTj += w_eff * mult_end * β_Rj
            end
            T_bar[j] += dH_dTj
        end
    end

    return _multiclock_reverse_sweep(abm, cav, Q_iso, T_bar, u_bar, η_bar)
end

"""
    multiclock_isolation_gradient(abm, family, scale_p, shape_p;
                                  objective = :area_uniso_T, n_samples = 400, seed = 1)

Exact unified gradient `(grad_u, grad_η)` for `MultiClockIsolationABM` across both
time-varying transmission controls `u ∈ R^K` AND adaptive testing/isolation rate `η_iso`,
combining multi-clock saltation IPA + infection-clock cavity-plateau boundary fluxes
(and isolation-clock boundary fluxes when `objective === :n_isolated_T`).

Supported objectives:
- `:area_uniso_T`: community un-isolated infectious person-days `∫_0^T I_uniso(t) dt`
- `:area_total_T`: total infectious person-days `∫_0^T I(t) dt`
- `:n_isolated_T`: discrete count of agents isolated before recovery and before `T`
"""
function multiclock_isolation_gradient(abm::MultiClockIsolationABM,
                                       family::Symbol, scale_p::Real, shape_p::Real;
                                       objective::Symbol = :area_uniso_T,
                                       n_samples::Int = 400, seed::Int = 1)
    (objective === :area_uniso_T || objective === :area_total_T || objective === :n_isolated_T) ||
        throw(ArgumentError("Unsupported objective :$objective."))
    abm.η_iso > 0.0 ||
        throw(DomainError(abm.η_iso, "Requires η_iso > 0 for two-sided multi-clock isolation gradients (η_iso == 0 has a one-sided right derivative)."))
    all(u -> u < 1.0, abm.net.u_sched) ||
        throw(DomainError(abm.net.u_sched, "Requires u_sched[m] < 1.0 on all bins for two-sided gradients."))
    net = abm.net
    N = net.N
    T = net.t_edges[end]
    K_bins = length(net.u_sched)
    η = abm.η_iso
    sc_f = Float64(scale_p); sh_f = Float64(shape_p)

    fset = Set(net.founders)
    sus_nodes = Int[i for i in 1:N if !(i in fset)]
    rng = Random.Xoshiro(UInt64(seed) ⊻ 0x243f6a8885a308d3)

    vals = Vector{Float64}(undef, n_samples)
    g_u_mat = zeros(Float64, K_bins, n_samples)
    g_η_vec = zeros(Float64, n_samples)

    Q_inf = Vector{Float64}(undef, N)
    Q_iso = Vector{Float64}(undef, N)
    D = Vector{Float64}(undef, N)

    @inline function _eval_obj(tr::MultiClockTrajectory)::Float64
        if objective === :area_uniso_T
            return tr.area_uniso_T
        elseif objective === :area_total_T
            return tr.area_total_T
        else
            return Float64(tr.n_isolated_T)
        end
    end

    for s in 1:n_samples
        @inbounds for i in 1:N
            Q_inf[i] = -log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0)))
            Q_iso[i] = -log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0)))
            D[i] = _abm_dwell_and_derivs(family, sc_f, sh_f, rand(rng)).D
        end

        base = simulate_multiclock_isolation_abm(abm, Q_inf, Q_iso, D; record_plateaus = true)
        vals[s] = _eval_obj(base)

        # 1. Multi-clock saltation IPA (zero for discrete :n_isolated_T)
        if objective !== :n_isolated_T
            T_bar0 = zeros(Float64, N)
            η_bar0 = 0.0
            @inbounds for i in 1:N
                Ti = base.t_inf[i]
                (isfinite(Ti) && Ti < T) || continue
                Ri = base.t_rec[i]
                Tiso = base.t_iso[i]
                if objective === :area_total_T
                    if Ri > T && !(i in fset)
                        T_bar0[i] = -1.0
                    end
                else
                    # area_uniso_T: contribution is min(Tiso, Ri, T) - Ti
                    if isfinite(Tiso) && Tiso < min(Ri, T)
                        # min = Tiso = Ti + Q_iso/η => contribution = Q_iso/η (independent of Ti!)
                        if η > 0.0
                            η_bar0 += -Q_iso[i] / (η * η)
                        end
                    elseif min(Ri, T) == T && !(i in fset)
                        # min = T => contribution = T - Ti => ∂/∂Ti = -1
                        T_bar0[i] = -1.0
                    end
                end
            end
            ipa = _multiclock_reverse_sweep(abm, base, Q_iso, T_bar0, zeros(Float64, K_bins), η_bar0)
            @inbounds for m in 1:K_bins
                g_u_mat[m, s] += ipa.grad_u[m]
            end
            g_η_vec[s] += ipa.grad_η
        else
            # Isolation-clock boundary flux for discrete :n_isolated_T!
            # For each infected host j (T_j < T), its isolation exposure is c_j^{iso} = η * (min(R_j, T) - T_j).
            # Crossing Q_j^{iso} = c_j^{iso} adds +1 to n_isolated_T!
            # Wait: c_j^{iso} is strictly independent of Q_j^{iso} ONLY when host j is clamped un-isolated!
            for j in 1:N
                # Clamp host j un-isolated (Q_iso[j] = Inf) to obtain cavity T_j^{(-j,iso)}
                q_save = Q_iso[j]
                Q_iso[j] = Inf
                cav_iso = (!isfinite(base.t_iso[j]) || base.t_iso[j] >= min(base.t_rec[j], T)) ?
                          base : simulate_multiclock_isolation_abm(abm, Q_inf, Q_iso, D)
                Q_iso[j] = q_save

                Tj = cav_iso.t_inf[j]
                (isfinite(Tj) && Tj < T) || continue
                dur_j = max(0.0, min(cav_iso.t_rec[j], T) - Tj)
                c_iso = η * dur_j
                w_iso = exp(-c_iso)
                # Direct derivative ∂c_iso/∂η = dur_j, plus indirect ∂c_iso/∂Tj = -η if Rj > T!
                T_bar_c = zeros(Float64, N)
                if cav_iso.t_rec[j] > T && !(j in fset)
                    T_bar_c[j] = -η
                end
                gc_iso = _multiclock_reverse_sweep(abm, cav_iso, Q_iso, T_bar_c, zeros(Float64, K_bins), dur_j)
                @inbounds for m in 1:K_bins
                    g_u_mat[m, s] += w_iso * gc_iso.grad_u[m]
                end
                g_η_vec[s] += w_iso * gc_iso.grad_η
            end
        end

        # 2. Infection-clock cavity-plateau boundary fluxes (exact even at λ_ext = 0!)
        for i in sus_nodes
            cav = !isfinite(base.t_inf[i]) ? base :
                  simulate_multiclock_isolation_abm(abm, Q_inf, Q_iso, D;
                                                    clamped_uninfected = i, record_plateaus = true)
            for plat in cav.plateaus_inf[i]
                plat.height > 0.0 || continue
                tr_minus = simulate_multiclock_isolation_abm(abm, Q_inf, Q_iso, D;
                                                             forced_node = i, forced_time = plat.t_off)
                f_minus = _eval_obj(tr_minus)
                f_plus = if !isfinite(plat.t_on) || plat.t_on >= T - 1e-12
                    _eval_obj(cav)
                else
                    tr_plus = simulate_multiclock_isolation_abm(abm, Q_inf, Q_iso, D;
                                                                forced_node = i, forced_time = plat.t_on)
                    _eval_obj(tr_plus)
                end
                Δf = f_minus - f_plus
                Δf == 0.0 && continue
                w_flux = Δf * exp(-plat.height)
                gc = _multiclock_plateau_grad(abm, cav, Q_iso, i, plat.t_off)
                @inbounds for m in 1:K_bins
                    g_u_mat[m, s] += w_flux * gc.grad_u[m]
                end
                g_η_vec[s] += w_flux * gc.grad_η
            end
        end
    end

    return (
        val_mean = _abm_mean(vals), val_se = _abm_se(vals),
        grad_u = Float64[_abm_mean(view(g_u_mat, m, :)) for m in 1:K_bins],
        grad_u_se = Float64[_abm_se(view(g_u_mat, m, :)) for m in 1:K_bins],
        grad_η = _abm_mean(g_η_vec), grad_η_se = _abm_se(g_η_vec),
    )
end

# ---------------------------------------------------------------------------
# 3. Large-Scale Accelerator A: Exact O(K_events log K_events + K) Linear-Time
#    Suffix-Sum Reverse Saltation Adjoint (Well-Mixed, Zero O(K_events^2) Loop)
# ---------------------------------------------------------------------------

"""
    wellmixed_saltation_linear_adjoint(Q_ord, D, I0, β0, u_sched, t_edges, T; λ_ext = 0.0)

Exact `O(K_events log K_events + K)` reverse-mode saltation adjoint for well-mixed
non-Markovian Sellke SIR under piecewise-constant controls `u_sched ∈ R^K`.
Eliminates BOTH the `O(K_events^2)` pairwise loop (via running suffix sums `M_suf`)
AND the `O(K_events * K)` bin matrix (via sparse incremental bin exposure intervals),
matching the dense quadratic sweep to machine precision (`< 1e-13`).
"""
function wellmixed_saltation_linear_adjoint(Q_ord::Vector{Float64}, D::Vector{Float64}, I0::Int,
                                            β0::Float64, u_sched::Vector{Float64},
                                            t_edges::Vector{Float64}, T::Float64;
                                            λ_ext::Float64 = 0.0)
    S0 = length(Q_ord)
    N = Float64(S0 + I0)
    K_bins = length(u_sched)
    β_bins = Float64[β0 * (1.0 - u_sched[m]) for m in 1:K_bins]

    # Forward event-driven simulation using a BinaryMinHeap for O(K_events log K_events) recoveries
    rec_heap = BinaryMinHeap{Float64}()
    area_T = 0.0
    for j in 1:I0
        push!(rec_heap, D[j])
    end

    t_sec = Float64[]
    r_sec = Float64[]
    dot_H = Float64[]
    sizehint!(t_sec, S0); sizehint!(r_sec, S0); sizehint!(dot_H, S0)

    # Sparse bin exposure segments: (infection_idx_after, bin_m, ∫I(t)dt in that piece)
    seg_k = Int[]
    seg_m = Int[]
    seg_val = Float64[]
    sizehint!(seg_k, S0 + K_bins)
    sizehint!(seg_m, S0 + K_bins)
    sizehint!(seg_val, S0 + K_bins)

    I_cur = I0
    H = 0.0
    t = 0.0
    next_k = 1
    bin_idx = 1

    while t < T - 1e-14
        while bin_idx < K_bins && t >= t_edges[bin_idx + 1] - 1e-14
            bin_idx += 1
        end
        t_bin_end = bin_idx < K_bins ? min(T, t_edges[bin_idx + 1]) : T
        t_next_rec = isempty(rec_heap) ? Inf : first(rec_heap)
        β_cur = β_bins[bin_idx]
        rate = λ_ext + (β_cur / N) * Float64(I_cur)
        t_next_inf = (next_k <= S0 && rate > 0.0) ? (t + max(0.0, Q_ord[next_k] - H) / rate) : Inf
        t_next = min(t_bin_end, t_next_rec, t_next_inf, T)
        dt = max(0.0, t_next - t)
        if dt > 0.0
            H += rate * dt
            if I_cur > 0
                piece = Float64(I_cur) * dt
                area_T += piece
                # This exposure occurs BEFORE infection `next_k` (so contributes to all k >= next_k)
                push!(seg_k, next_k)
                push!(seg_m, bin_idx)
                push!(seg_val, piece)
            end
            t = t_next
        end
        t >= T - 1e-14 && break

        if t_next_inf <= t_next_rec && t_next_inf <= t_bin_end && next_k <= S0
            push!(t_sec, t)
            rj = t + D[I0 + next_k]
            push!(r_sec, rj)
            push!(dot_H, rate)
            I_cur += 1
            push!(rec_heap, rj)
            next_k += 1
        elseif t_next_rec <= t_bin_end && !isempty(rec_heap)
            pop!(rec_heap)
            I_cur -= 1
        else
            bin_idx = min(K_bins, bin_idx + 1)
        end
    end

    n_sec = length(t_sec)
    grad_u = zeros(Float64, K_bins)
    n_sec == 0 && return (area_T = area_T, final_size_T = 0, grad_u = grad_u, n_events = 0)

    # Exact O(n_sec log n_sec) reverse pass via suffix sums M_suf[k] = ∑_{l=k}^{n_sec} μ_l!
    # For each k from n_sec down to 1:
    #   T_bar[k] = w_k + (1/N) * (β(R_k) * S_after(R_k) - β(T_k) * M_suf[k + 1])
    #   μ_k = -T_bar[k] / dot_H[k]
    #   M_suf[k] = M_suf[k + 1] + μ_k
    M_suf = zeros(Float64, n_sec + 1)
    @inbounds for k in n_sec:-1:1
        w_k = r_sec[k] > T ? -1.0 : 0.0
        s_all = M_suf[k + 1]
        # Every l with t_sec[l] > r_sec[k] strictly satisfies l > k (since r_sec[k] > t_sec[k])!
        idx_after = searchsortedlast(t_sec, r_sec[k]) + 1
        s_after = idx_after <= n_sec ? M_suf[idx_after] : 0.0
        β_Tk = _abm_beta_at(t_sec[k], t_edges, β_bins)
        β_Rk = idx_after <= n_sec ? _abm_beta_at(r_sec[k], t_edges, β_bins) : 0.0
        tb = w_k + (β_Rk * s_after - β_Tk * s_all) / N
        μ_k = -tb / dot_H[k]
        M_suf[k] = s_all + μ_k
    end

    # Exact O(#segments) accumulation of grad_u[m] = -(β0/N) * ∑_{seg} M_suf[seg_k] * seg_val!
    scale_u = -β0 / N
    @inbounds for p in eachindex(seg_k)
        k_start = seg_k[p]
        k_start <= n_sec || continue
        grad_u[seg_m[p]] += scale_u * M_suf[k_start] * seg_val[p]
    end

    return (area_T = area_T, final_size_T = n_sec, grad_u = grad_u, n_events = n_sec)
end

# ---------------------------------------------------------------------------
# 4. Large-Scale Accelerator B: Chernoff-Banded Log-Space Sellke Bridge
#    Exact-to-Machine-Precision O(S_0^2) Forward + Reverse Adjoint
# ---------------------------------------------------------------------------

@inline function _abm_logbinom_pmf(lfact::Vector{Float64}, m::Int, d::Int,
                                   logp::Float64, logq::Float64)::Float64
    (d < 0 || d > m) && return -Inf
    return lfact[m + 1] - lfact[d + 1] - lfact[m - d + 1] +
           (d == 0 ? 0.0 : Float64(d) * logp) +
           ((m - d) == 0 ? 0.0 : Float64(m - d) * logq)
end

@inline function _abm_binom_score(m::Int, d::Int, δ::Float64)::Float64
    d == 0 && return -Float64(m)
    return Float64(d) / expm1(δ) - Float64(m - d)
end

"""
    sellke_bridge_banded_and_adjoint(δ_seq, v; tail_tol = 1e-16)

Chernoff-banded `O(S_0^2)` (assuming bounded per-shell mean `m * (1 - e^{-δ_j}) = O(1)` and
fixed `tail_tol`) forward lattice + single reverse-mode adjoint for the Rao–Blackwellized
well-mixed Sellke bridge (`S_0` up to `500+` with zero overflow; set `tail_tol = 0.0` for
exact unpruned `O(S_0^3)` reference). Supports exact right-derivatives at zero increments
`δ_j == 0` via `B'(m, 0; 0^+) = -m` and `B'(m, 1; 0^+) = +m`.
"""
function sellke_bridge_banded_and_adjoint(δ_seq::AbstractVector{Float64},
                                          v::AbstractVector{Float64};
                                          tail_tol::Float64 = 1e-16)
    S0 = length(δ_seq) - 1
    length(v) == S0 + 1 || throw(ArgumentError("length(v) must equal S0 + 1"))
    pmf = zeros(Float64, S0 + 1)
    d_delta = zeros(Float64, S0 + 1)

    δ1 = max(0.0, δ_seq[1])
    pmf[1] = exp(-Float64(S0) * δ1)
    d_delta[1] += -Float64(S0) * v[1] * pmf[1]
    S0 == 0 && return (val = v[1], pmf = pmf, d_delta = d_delta)

    lfact = Float64[loggamma(k + 1) for k in 0:S0]
    α = [zeros(Float64, S0 - j + 1) for j in 1:S0]
    active_lo = fill(S0 + 1, S0)
    active_hi = fill(0, S0)

    if δ1 > 0.0
        p1 = -expm1(-δ1)
        logp1 = δ1 > 1.0 ? log1p(-exp(-δ1)) : log(p1)
        logq1 = -δ1
        d_star = clamp(floor(Int, Float64(S0 + 1) * p1), 1, S0)
        peak = exp(_abm_logbinom_pmf(lfact, S0, d_star, logp1, logq1))
        thresh = tail_tol * max(peak, 1e-300)
        lo = d_star
        hi = d_star
        α[1][d_star] = peak
        for r in (d_star + 1):S0
            val_r = exp(_abm_logbinom_pmf(lfact, S0, r, logp1, logq1))
            α[1][r] = val_r
            hi = r
            tail_tol > 0.0 && val_r < thresh && break
        end
        for r in (d_star - 1):-1:1
            val_r = exp(_abm_logbinom_pmf(lfact, S0, r, logp1, logq1))
            α[1][r] = val_r
            lo = r
            tail_tol > 0.0 && val_r < thresh && break
        end
        active_lo[1] = lo
        active_hi[1] = hi
    end

    # Forward banded sweep j = 2..S0
    @inbounds for j in 2:S0
        prev_lo = active_lo[j - 1]
        prev_hi = active_hi[j - 1]
        prev_lo > prev_hi && continue
        δj = max(0.0, δ_seq[j])
        prev = α[j - 1]
        cur = α[j]
        if δj == 0.0
            lo_new = max(j, prev_lo)
            hi_new = prev_hi
            for r in lo_new:hi_new
                cur[r - j + 1] = prev[r - (j - 1) + 1]
            end
            active_lo[j] = lo_new
            active_hi[j] = hi_new
            continue
        end
        pj = -expm1(-δj)
        logpj = δj > 1.0 ? log1p(-exp(-δj)) : log(pj)
        logqj = -δj
        lo_new = S0 + 1
        hi_new = 0
        for r_prev in prev_lo:prev_hi
            ap = prev[r_prev - (j - 1) + 1]
            ap == 0.0 && continue
            m = S0 - r_prev
            d_min = max(0, j - r_prev)
            d_star = clamp(floor(Int, Float64(m + 1) * pj), d_min, m)
            peak = exp(_abm_logbinom_pmf(lfact, m, d_star, logpj, logqj))
            thresh = tail_tol * max(peak, 1e-300)

            r_s = r_prev + d_star
            cur[r_s - j + 1] += ap * peak
            r_s < lo_new && (lo_new = r_s)
            r_s > hi_new && (hi_new = r_s)

            for d in (d_star + 1):m
                tr = exp(_abm_logbinom_pmf(lfact, m, d, logpj, logqj))
                r = r_prev + d
                cur[r - j + 1] += ap * tr
                r > hi_new && (hi_new = r)
                tail_tol > 0.0 && tr < thresh && break
            end
            for d in (d_star - 1):-1:d_min
                tr = exp(_abm_logbinom_pmf(lfact, m, d, logpj, logqj))
                r = r_prev + d
                cur[r - j + 1] += ap * tr
                r < lo_new && (lo_new = r)
                tail_tol > 0.0 && tr < thresh && break
            end
        end
        if tail_tol > 0.0 && lo_new <= hi_new
            cmax = 0.0
            for r in lo_new:hi_new
                v_r = cur[r - j + 1]
                v_r > cmax && (cmax = v_r)
            end
            cthr = tail_tol * max(cmax, 1e-300)
            while lo_new <= hi_new && cur[lo_new - j + 1] < cthr
                lo_new += 1
            end
            while hi_new >= lo_new && cur[hi_new - j + 1] < cthr
                hi_new -= 1
            end
        end
        active_lo[j] = lo_new
        active_hi[j] = hi_new
    end

    # Terminal assembly + terminal no-crossing pullbacks
    val = v[1] * pmf[1]
    α_bar = [zeros(Float64, S0 - j + 1) for j in 1:S0]
    @inbounds for z in 1:S0
        n_rem = S0 - z
        δ_stop = max(0.0, δ_seq[z + 1])
        surv = n_rem == 0 ? 1.0 : exp(-Float64(n_rem) * δ_stop)
        pz = α[z][1] * surv
        pmf[z + 1] = pz
        val += v[z + 1] * pz
        α_bar[z][1] += v[z + 1] * surv
        if n_rem > 0
            d_delta[z + 1] += -Float64(n_rem) * v[z + 1] * pz
        end
    end

    # Banded reverse sweep j = S0 down to 2 (also supports exact right-derivative at δ_j == 0!)
    # Note: if an earlier step had δ_l == 0, `α_bar[j-1]` must still be propagated from `j` down
    # so that the emerging d=1 transition at δ_l == 0 receives exact downstream sensitivity!
    @inbounds for j in S0:-1:2
        δj = max(0.0, δ_seq[j])
        prev = α[j - 1]
        prev_bar = α_bar[j - 1]
        cur_bar = α_bar[j]
        if δj == 0.0
            # B(m, 0; 0) = 1, B'(m, 0; 0^+) = -m, B'(m, 1; 0^+) = +m, B'(m, d>=2; 0^+) = 0
            acc_dδ = 0.0
            for r_prev in (j - 1):S0
                m = S0 - r_prev
                cb0 = r_prev >= j ? cur_bar[r_prev - j + 1] : 0.0
                cb1 = (r_prev + 1 <= S0) ? cur_bar[(r_prev + 1) - j + 1] : 0.0
                if r_prev >= j
                    prev_bar[r_prev - (j - 1) + 1] += cb0
                end
                ap = prev[r_prev - (j - 1) + 1]
                if ap != 0.0 && m > 0
                    acc_dδ += ap * Float64(m) * (cb1 - cb0)
                end
            end
            d_delta[j] += acc_dδ
            continue
        end
        # If any earlier increment δ_1..δ_{j-1} is zero, propagate over full r_prev range so
        # α_bar[l] is exact for the emerging d = 1 derivative at δ_l == 0!
        prev_lo = active_lo[j - 1]
        prev_hi = active_hi[j - 1]
        has_zero_before = any(l -> δ_seq[l] <= 0.0, 1:(j - 1))
        rp_lo = has_zero_before ? (j - 1) : prev_lo
        rp_hi = has_zero_before ? S0 : prev_hi
        rp_lo > rp_hi && continue

        pj = -expm1(-δj)
        logpj = δj > 1.0 ? log1p(-exp(-δj)) : log(pj)
        logqj = -δj
        acc_dδ = 0.0
        for r_prev in rp_lo:rp_hi
            ap = prev[r_prev - (j - 1) + 1]
            m = S0 - r_prev
            d_min = max(0, j - r_prev)
            d_star = clamp(floor(Int, Float64(m + 1) * pj), d_min, m)
            peak = exp(_abm_logbinom_pmf(lfact, m, d_star, logpj, logqj))
            thresh = tail_tol * max(peak, 1e-300)

            pb = 0.0
            cb_s = cur_bar[r_prev + d_star - j + 1]
            if cb_s != 0.0
                pb += cb_s * peak
                if ap != 0.0
                    acc_dδ += cb_s * ap * peak * _abm_binom_score(m, d_star, δj)
                end
            end
            for d in (d_star + 1):m
                tr = exp(_abm_logbinom_pmf(lfact, m, d, logpj, logqj))
                cb = cur_bar[r_prev + d - j + 1]
                if cb != 0.0
                    pb += cb * tr
                    if ap != 0.0
                        acc_dδ += cb * ap * tr * _abm_binom_score(m, d, δj)
                    end
                end
                tail_tol > 0.0 && tr < thresh && break
            end
            for d in (d_star - 1):-1:d_min
                tr = exp(_abm_logbinom_pmf(lfact, m, d, logpj, logqj))
                cb = cur_bar[r_prev + d - j + 1]
                if cb != 0.0
                    pb += cb * tr
                    if ap != 0.0
                        acc_dδ += cb * ap * tr * _abm_binom_score(m, d, δj)
                    end
                end
                tail_tol > 0.0 && tr < thresh && break
            end
            prev_bar[r_prev - (j - 1) + 1] += pb
        end
        d_delta[j] += acc_dδ
    end

    # Reverse pass at j = 1 (including exact right-derivative B'(S0, 1; 0^+) = S0 when δ1 == 0!)
    if δ1 > 0.0 && active_lo[1] <= active_hi[1]
        p1 = -expm1(-δ1)
        logp1 = δ1 > 1.0 ? log1p(-exp(-δ1)) : log(p1)
        logq1 = -δ1
        acc_d1 = 0.0
        @inbounds for r in active_lo[1]:active_hi[1]
            cb = α_bar[1][r]
            cb == 0.0 && continue
            tr = exp(_abm_logbinom_pmf(lfact, S0, r, logp1, logq1))
            acc_d1 += cb * tr * _abm_binom_score(S0, r, δ1)
        end
        d_delta[1] += acc_d1
    elseif δ1 == 0.0
        # Terminal pullback already added -S0 * v[1]; emerging d = 1 adds +S0 * α_bar[1][1]
        d_delta[1] += Float64(S0) * α_bar[1][1]
    end

    return (val = val, pmf = pmf, d_delta = d_delta)
end
