# ===========================================================================
# Compositional Dual Trajectories: Open Epidemic Machines, Stateful
# Observation Channels, Belief/Control Feedback Loops & Keyed Surveillance
# Counterfactuals (ADR-014 — Sellke.Experimental)
# ===========================================================================
#
# Factors any outbreak-surveillance-control loop into three independently
# swappable synchronous Moore machines with domain-separated random streams:
#   1. AbstractEpidemicMachine   : (X_t, A_t, ω_epi)  -> X_{t+1}
#   2. AbstractObservationChannel: (O_t, X_t, U_t, ω_obs) -> (O_{t+1}, Y_t)
#   3. AbstractBeliefController  : (B_t, Y_t, ω_ctrl) -> (B_{t+1}, U_{t+1}, A_{t+1})
#
# Non-leakage is enforced structurally by `run_dual_trajectory`: controllers
# only ever receive observations `Y_t` (never `X_t` or the epidemic machine).

# ---------------------------------------------------------------------------
# Internal helpers (placed above docstrings)
# ---------------------------------------------------------------------------

function _dt_domain_rng(tag::Symbol, seed::Integer)::MersenneTwister
    return MersenneTwister(hash((tag, Int(seed))))
end

function _dt_sample_multinomial(n::Int, probs::Vector{Float64}, rng::AbstractRNG)::Vector{Int}
    L = length(probs)
    out = zeros(Int, L)
    n <= 0 && return out
    # Suffix sums avoid floating-point drift from repeated subtraction
    suffix = Vector{Float64}(undef, L)
    acc = 0.0
    @inbounds for i in L:-1:1
        acc += probs[i]
        suffix[i] = acc
    end
    rem = n
    @inbounds for i in 1:(L - 1)
        rem <= 0 && break
        pi = probs[i]
        pi <= 0.0 && continue
        rem_p = suffix[i]
        p_cond = rem_p > 0.0 ? min(1.0, pi / rem_p) : 1.0
        k = p_cond >= 1.0 ? rem : rand(rng, Binomial(rem, p_cond))
        out[i] = k
        rem -= k
    end
    out[L] = rem
    return out
end

function _dt_normalize_delay_weights(w::AbstractVector{<:Real})::Vector{Float64}
    isempty(w) && throw(ArgumentError("delay_weights must be non-empty."))
    wf = Float64.(collect(w))
    all(x -> isfinite(x) && x >= 0.0, wf) ||
        throw(ArgumentError("delay_weights must be finite and non-negative."))
    s = sum(wf)
    s > 0.0 || throw(ArgumentError("delay_weights must have positive sum."))
    return wf ./ s
end

# ---------------------------------------------------------------------------
# 1. Abstract Open-Machine Interfaces & DualTrajectory Container
# ---------------------------------------------------------------------------

"""
    AbstractEpidemicMachine

Abstract supertype for steppable open latent epidemic machines in a
compositional `DualTrajectory` wiring loop. Subtypes implement:
- `read_true_state(m)` -> immutable snapshot of true latent state `X_k`
- `step_epidemic!(m, control_action, rng)` -> advances `X_k -> X_{k+1}`
"""
abstract type AbstractEpidemicMachine end

"""
    AbstractObservationChannel

Abstract supertype for stateful surveillance/observation channels mapping
`(X_k, U_k, O_{k-1}, ω_obs) -> (O_k, Y_k)`. Subtypes implement:
- `read_obs_state(ch)` -> immutable snapshot of observation/queue state `O_k`
- `observe_step!(ch, true_snap, test_action, rng)` -> emits `Y_k`
"""
abstract type AbstractObservationChannel end

"""
    AbstractBeliefController

Abstract supertype for `F_k^{obs}`-adapted belief and control machines that
observe ONLY `Y_k` (never `X_k`). Subtypes implement:
- `predict_belief!(ctrl, step, prev_control_action, rng)` (default no-op)
- `choose_test_action(ctrl, step, rng)` (default `nothing`)
- `assimilate_and_control!(ctrl, obs_y, step, rng)` -> returns control action `A_k`
- `read_belief_state(ctrl)` -> immutable snapshot of belief/policy state `B_k`
"""
abstract type AbstractBeliefController end

predict_belief!(ctrl::AbstractBeliefController, step::Int, prev_control_action, rng::AbstractRNG) = ctrl
choose_test_action(ctrl::AbstractBeliefController, step::Int, rng::AbstractRNG) = nothing

"""
    DualTrajectory

Paired record of a compositional open-machine run (`run_dual_trajectory`),
preserving both the latent true epidemic trajectory and the parallel
observed/surveillance/belief/action trajectories:
- `steps::Vector{Int}` (`0:K`)
- `true_states::Vector{Any}` (`X_0 .. X_K`)
- `obs_states::Vector{Any}` (`O_0 .. O_K`, e.g., pending lab/report queues)
- `observations::Vector{Any}` (`Y_0 .. Y_K`)
- `belief_states::Vector{Any}` (`B_0 .. B_K`, e.g., filtered posteriors/triggers)
- `test_actions::Vector{Any}` (`U_0 .. U_K`, testing effort chosen from `Y_{0:k-1}`)
- `control_actions::Vector{Any}` (`A_0 .. A_K`, interventions applied to `k -> k+1`)
- `epi_seed::Int`, `obs_seed::Int`, `ctrl_seed::Int`
"""
struct DualTrajectory
    steps::Vector{Int}
    true_states::Vector{Any}
    obs_states::Vector{Any}
    observations::Vector{Any}
    belief_states::Vector{Any}
    test_actions::Vector{Any}
    control_actions::Vector{Any}
    epi_seed::Int
    obs_seed::Int
    ctrl_seed::Int
end

function Base.show(io::IO, tr::DualTrajectory)
    print(io, "DualTrajectory(steps=0:", tr.steps[end],
          ", epi_seed=", tr.epi_seed, ", obs_seed=", tr.obs_seed,
          ", ctrl_seed=", tr.ctrl_seed, ")")
end

# ---------------------------------------------------------------------------
# 2. Latent Epidemic Machines
# ---------------------------------------------------------------------------

function _dt_resolve_incidence_weights(adapted,
                                       susceptible_species::Union{Nothing, Symbol},
                                       incidence_reactions)::Union{Nothing, Dict{Int, Int}}
    n_rx = length(adapted.reactions)
    if incidence_reactions !== nothing
        w = Dict{Int, Int}()
        for r in incidence_reactions
            ri = Int(r)
            (1 <= ri <= n_rx) ||
                throw(ArgumentError("incidence_reactions index $ri out of bounds 1:$n_rx."))
            w[ri] = 1
        end
        return w
    end
    susceptible_species === nothing && return nothing
    sidx = findfirst(==(susceptible_species), adapted.species_names)
    sidx === nothing &&
        throw(ArgumentError("susceptible_species :$susceptible_species not found in $(adapted.species_names)."))
    w = Dict{Int, Int}()
    for rx in adapted.reactions
        s_delta = 0
        has_other_prod = false
        for (sp_i, net_c) in rx.net
            if sp_i == sidx
                s_delta += net_c
            elseif net_c > 0
                has_other_prod = true
            end
        end
        if s_delta < 0 && has_other_prod
            w[rx.index] = -s_delta
        end
    end
    return w
end

"""
    SellkeDiscreteMachine(prob::SellkeProblem, alg::SellkeDiscrete;
                          epi_seed = 1, mutable_params = Symbol[],
                          susceptible_species = :S,
                          incidence_reactions = nothing,
                          maxevents = nothing)

Open latent epidemic machine wrapping core `Sellke.start_discrete` /
`Sellke.advance_to!` / `Sellke.schedule_effect!` on a keyed Philox4x64
`SellkeNoise(epi_seed, 1)` tape with event-ledger incidence tracking
(`save_events = true`).

True step incidence (`new_infections`) is counted directly from reaction firings
in `state.ev_rxs` over `(t_{k-1}, t_k]` rather than net susceptible differences,
so SIRS waning, births, and demography never mask true infection counts. By
default (`incidence_reactions = nothing`, `susceptible_species = :S`), any
reaction that consumes `susceptible_species` and produces another species is
counted; pass explicit `incidence_reactions = [1, ...]` to customize, or set
`susceptible_species = nothing` (without `incidence_reactions`) to emit
`new_infections = missing`.

Accepts control actions:
- `nothing` or empty `Pair` vector (no-op)
- `Pair{Symbol, <:Real}` or `Pair{Symbol, <:AbstractInterventionEffect}`
  (e.g., `:β => ScaleEffect(0.3)`, `:β => 0.2`) applied immediately at `t_now`
- `AbstractVector{<:Pair}` or `AbstractDict{Symbol, <:Real}` applied immediately
  at `t_now`
- `ScheduledIntervention` (must have empty `state_pulses` and `time >= t_now`)
- `InterventionAtom` (`TimeSpan` parameter atom with `support.lo >= t_now`)
"""
mutable struct SellkeDiscreteMachine <: AbstractEpidemicMachine
    state::DiscreteSimulationState
    dt::Float64
    step::Int
    incidence_weights::Union{Nothing, Dict{Int, Int}}
    last_ev_len::Int
    last_new_infections::Union{Missing, Int}
    species_names::Vector{Symbol}
    control_history::Vector{Tuple{Int, Any}}
end

function SellkeDiscreteMachine(prob::SellkeProblem,
                               alg::SellkeDiscrete;
                               epi_seed::Integer = 1,
                               mutable_params::AbstractVector{Symbol} = Symbol[],
                               susceptible_species::Union{Nothing, Symbol} = :S,
                               incidence_reactions = nothing,
                               maxevents = nothing)
    noise = SellkeNoise(Int(epi_seed), 1)
    st = start_discrete(prob, alg, noise;
                        save_events = true,
                        maxevents = maxevents,
                        mutable_params = collect(Symbol, mutable_params))
    sp_names = copy(st.adapted.species_names)
    inc_w = _dt_resolve_incidence_weights(st.adapted, susceptible_species, incidence_reactions)
    init_ev_len = st.ev_rxs === nothing ? 0 : length(st.ev_rxs)
    init_inc = inc_w === nothing ? missing : 0
    return SellkeDiscreteMachine(st, alg.dt, 0, inc_w, init_ev_len, init_inc,
                                 sp_names, Tuple{Int, Any}[])
end

function read_true_state(m::SellkeDiscreteMachine)
    return (step = m.step,
            time = m.state.st.t,
            counts = Int.(copy(m.state.u)),
            species_names = m.species_names,
            new_infections = m.last_new_infections)
end

function step_epidemic!(m::SellkeDiscreteMachine, control_action, rng::AbstractRNG)
    t_now = m.state.st.t
    t_end = m.state.t_end
    tol = 1e-12 * max(1.0, abs(m.state.t0), isfinite(t_end) ? abs(t_end) : 0.0, m.dt)
    if isfinite(t_end) && t_now >= t_end - tol
        throw(ArgumentError("SellkeDiscreteMachine has already reached problem horizon t_end = $t_end at step $(m.step); cannot step further."))
    end

    if control_action !== nothing
        applied = false
        if control_action isa ScheduledIntervention
            !isempty(control_action.state_pulses) &&
                throw(ArgumentError("SellkeDiscreteMachine does not support StatePulse entries in ScheduledIntervention."))
            schedule_effect!(m.state, control_action)
            applied = true
        elseif control_action isa InterventionAtom
            schedule_effect!(m.state, control_action)
            applied = true
        elseif control_action isa Pair{Symbol, <:Real} ||
               control_action isa Pair{Symbol, <:AbstractInterventionEffect}
            schedule_effect!(m.state, control_action, t_now)
            applied = true
        elseif control_action isa AbstractDict{Symbol, <:Real}
            if !isempty(control_action)
                schedule_effect!(m.state, control_action, t_now)
                applied = true
            end
        elseif control_action isa AbstractVector{<:Pair}
            if !isempty(control_action)
                if control_action isa AbstractVector{<:Pair{Symbol, <:Real}} ||
                   control_action isa AbstractVector{<:Pair{Symbol, <:AbstractInterventionEffect}}
                    schedule_effect!(m.state, control_action, t_now)
                else
                    norm_pairs = Pair{Symbol, AbstractInterventionEffect}[]
                    for p in control_action
                        k = p.first
                        k isa Symbol || throw(ArgumentError("Control pair key must be a Symbol; got $(typeof(k))."))
                        v = p.second
                        eff = v isa AbstractInterventionEffect ? v :
                              (v isa Real ? SetEffect(Float64(v)) :
                               throw(ArgumentError("Control pair value for :$k must be Real or AbstractInterventionEffect; got $(typeof(v)).")))
                        push!(norm_pairs, k => eff)
                    end
                    schedule_effect!(m.state, norm_pairs, t_now)
                end
                applied = true
            end
        elseif control_action isa AbstractInterventionEffect
            throw(ArgumentError("Untargeted AbstractInterventionEffect ($(typeof(control_action))) requires a target parameter pair, e.g., :β => $(control_action)."))
        elseif control_action isa AbstractVector && isempty(control_action)
            # explicit empty vector no-op
        else
            throw(ArgumentError("Unsupported control_action type $(typeof(control_action)) for SellkeDiscreteMachine."))
        end
        if applied
            push!(m.control_history, (m.step, deepcopy(control_action)))
        end
    end

    t_raw = m.state.t0 + (m.step + 1) * m.dt
    t_next = isfinite(t_end) ? min(t_end, t_raw) : t_raw
    advance_to!(m.state, t_next)
    if m.state.st.retcode != SciMLBase.ReturnCode.Success
        error("SellkeDiscreteMachine terminated early with retcode = $(m.state.st.retcode) at t = $(m.state.st.t); increase `maxevents`.")
    end
    m.step += 1

    ev_rxs = m.state.ev_rxs
    ev_len = ev_rxs === nothing ? 0 : length(ev_rxs)
    if m.incidence_weights !== nothing
        inc = 0
        if ev_rxs !== nothing
            @inbounds for idx in (m.last_ev_len + 1):ev_len
                inc += get(m.incidence_weights, ev_rxs[idx], 0)
            end
        end
        m.last_new_infections = inc
    else
        m.last_new_infections = missing
    end
    m.last_ev_len = ev_len
    return m
end

"""
    NetworkSIRMachine(P, rec, founders; prior = nothing, init_seed = 1)

Open latent epidemic machine for discrete-time network SIR with individual
node states `x ∈ {0=S, 1=I, 2=R}^N`, exact log-survival transition arithmetic,
and support for node isolation and transmission-scaling control actions.

Accepts control actions:
- `nothing`: no change
- `NamedTuple` with optional keys drawn strictly from
  `(:isolate_nodes, :edge_scale, :hazard_scale)`:
  - `isolate_nodes::AbstractVector{<:Integer}`: permanently isolate listed nodes
  - `edge_scale::Real >= 0`: linear edge probability multiplier `min(1, edge_scale * P[i, j])`
  - `hazard_scale::Real >= 0`: exact hazard multiplier (`1 - p_eff = (1 - p)^hazard_scale`)
- `AbstractVector{<:Integer}`: shorthand for `(isolate_nodes = action,)`
"""
mutable struct NetworkSIRMachine <: AbstractEpidemicMachine
    N::Int
    P::Matrix{Float64}
    in_nbrs::Vector{Vector{Int}}
    in_vals::Vector{Vector{Float64}}
    rec::Vector{Float64}
    x::Vector{Int8}
    isolated::BitVector
    edge_scale::Float64
    hazard_scale::Float64
    step::Int
    last_new_infections::Int
    last_newly_infected_nodes::Vector{Int}
end

function NetworkSIRMachine(P::AbstractMatrix{<:Real},
                           rec::AbstractVector{<:Real},
                           founders::AbstractVector{<:Integer};
                           prior = nothing,
                           init_seed::Integer = 1)
    Pf = _sp_validate_prob_matrix(P)
    N = size(Pf, 1)
    rf = _sp_validate_rec_probs(rec, N)
    s0, a0, _ = _sp_build_prior(N, founders, prior)
    adj = _sp_sparse_adj(Pf)
    rng = _dt_domain_rng(:sellke_dual_net_init, init_seed)
    x = Vector{Int8}(undef, N)
    @inbounds for i in 1:N
        u = rand(rng)
        x[i] = u < s0[i] ? Int8(0) : (u < s0[i] + a0[i] ? Int8(1) : Int8(2))
    end
    return NetworkSIRMachine(N, Pf, adj.in_nbrs, adj.in_vals, rf, x, falses(N),
                             1.0, 1.0, 0, 0, Int[])
end

function read_true_state(m::NetworkSIRMachine)
    nS = 0; nI = 0; nR = 0
    @inbounds for xi in m.x
        if xi == 0
            nS += 1
        elseif xi == 1
            nI += 1
        else
            nR += 1
        end
    end
    return (step = m.step,
            node_states = copy(m.x),
            counts = (S = nS, I = nI, R = nR),
            new_infections = m.last_new_infections,
            newly_infected_nodes = copy(m.last_newly_infected_nodes),
            isolated = copy(m.isolated),
            edge_scale = m.edge_scale,
            hazard_scale = m.hazard_scale)
end

function step_epidemic!(m::NetworkSIRMachine, control_action, rng::AbstractRNG)
    # Validate and apply control action atomically before transitioning step k -> k+1
    if control_action !== nothing
        if control_action isa AbstractVector{<:Integer}
            idxs = Int[Int(v) for v in control_action]
            for i in idxs; (1 <= i <= m.N) || throw(BoundsError(1:m.N, i)); end
            for i in idxs; m.isolated[i] = true; end
        elseif control_action isa NamedTuple
            for k in keys(control_action)
                (k === :isolate_nodes || k === :edge_scale || k === :hazard_scale) ||
                    throw(ArgumentError("Unknown control_action key :$k for NetworkSIRMachine; expected :isolate_nodes, :edge_scale, or :hazard_scale."))
            end
            iso_list = haskey(control_action, :isolate_nodes) ? Int[Int(v) for v in control_action.isolate_nodes] : Int[]
            for i in iso_list; (1 <= i <= m.N) || throw(BoundsError(1:m.N, i)); end
            new_scale = haskey(control_action, :edge_scale) ? Float64(control_action.edge_scale) : m.edge_scale
            (isfinite(new_scale) && new_scale >= 0.0) ||
                throw(ArgumentError("edge_scale must be finite and >= 0; got $new_scale."))
            new_hscale = haskey(control_action, :hazard_scale) ? Float64(control_action.hazard_scale) : m.hazard_scale
            (isfinite(new_hscale) && new_hscale >= 0.0) ||
                throw(ArgumentError("hazard_scale must be finite and >= 0; got $new_hscale."))
            for i in iso_list; m.isolated[i] = true; end
            m.edge_scale = new_scale
            m.hazard_scale = new_hscale
        else
            throw(ArgumentError("Unsupported control_action type $(typeof(control_action)) for NetworkSIRMachine."))
        end
    end

    N = m.N
    xn = Vector{Int8}(undef, N)
    newly_inf = Int[]
    sc = m.edge_scale
    hs = m.hazard_scale
    @inbounds for i in 1:N
        xi = m.x[i]
        if xi == 0
            if m.isolated[i] || sc == 0.0 || hs == 0.0
                xn[i] = Int8(0)
            else
                lsurv = 0.0
                nbrs = m.in_nbrs[i]
                vals = m.in_vals[i]
                for k in eachindex(nbrs)
                    src = nbrs[k]
                    if !m.isolated[src] && m.x[src] == 1
                        p_eff = min(1.0, sc * vals[k])
                        lsurv += hs * _sp_log1m(p_eff)
                    end
                end
                p_inf = _sp_one_minus_exp(lsurv)
                if p_inf > 0.0 && rand(rng) < p_inf
                    xn[i] = Int8(1)
                    push!(newly_inf, i)
                else
                    xn[i] = Int8(0)
                end
            end
        elseif xi == 1
            xn[i] = (m.rec[i] > 0.0 && rand(rng) < m.rec[i]) ? Int8(2) : Int8(1)
        else
            xn[i] = Int8(2)
        end
    end
    copyto!(m.x, xn)
    m.step += 1
    m.last_new_infections = length(newly_inf)
    m.last_newly_infected_nodes = newly_inf
    return m
end

"""
    LocalSIRPop(S0, I0, R0, γ; dt = 1.0)

Open Moore-style local discrete SIR population (`Categorical_Sellke_Semantics.md §6`):
exposes prevalence `I / N` as its beginning-of-step output and consumes an
external hazard increment `h_in >= 0` synchronously during each update
(`p_inf = 1 - exp(-h_in)`, `p_rec = 1 - exp(-γ * dt)`).
"""
mutable struct LocalSIRPop
    S::Int
    I::Int
    R::Int
    N::Int
    γ::Float64
    dt::Float64
    last_new_infections::Int
    function LocalSIRPop(S0::Integer, I0::Integer, R0::Integer, γ::Real; dt::Real = 1.0)
        s = Int(S0); i = Int(I0); r = Int(R0)
        (s >= 0 && i >= 0 && r >= 0 && s + i + r >= 1) ||
            throw(ArgumentError("LocalSIRPop requires nonnegative counts with N >= 1."))
        gf = Float64(γ); dtf = Float64(dt)
        (isfinite(gf) && gf >= 0.0 && isfinite(dtf) && dtf > 0.0) ||
            throw(ArgumentError("LocalSIRPop requires finite γ >= 0 and dt > 0."))
        return new(s, i, r, s + i + r, gf, dtf, 0)
    end
end

"""
    CoupledPopulationsMachine(pops::Vector{LocalSIRPop}, β_matrix::AbstractMatrix{<:Real})

Synchronous parallel wiring of `L` open `LocalSIRPop` Moore machines via mixing
matrix `β_matrix` (`L × L`, nonnegative): at step `k`, every population exposes
its beginning-of-step infectious prevalence `I_b / N_b`, the wiring diagram
computes hazard inputs `h_a = dt_a * ∑_b β_matrix[a, b] * (I_b / N_b)`, and all
local populations commit their Binomial transitions synchronously (zero
algebraic loops, exact law parity with a monolithic multitype chain-binomial).

Accepts control actions `nothing` or `(β_scale = c,)` / `(β_matrix = B_new,)`
scaling or replacing the coupling matrix for step `k -> k+1`.
"""
mutable struct CoupledPopulationsMachine <: AbstractEpidemicMachine
    pops::Vector{LocalSIRPop}
    β_matrix::Matrix{Float64}
    β_scale::Float64
    step::Int
    last_new_infections::Int
end

function CoupledPopulationsMachine(pops::AbstractVector{LocalSIRPop},
                                   β_matrix::AbstractMatrix{<:Real})
    L = length(pops)
    L >= 1 || throw(ArgumentError("CoupledPopulationsMachine requires at least 1 population."))
    size(β_matrix) == (L, L) ||
        throw(ArgumentError("β_matrix must be ($L, $L); got $(size(β_matrix))."))
    Bf = Float64.(β_matrix)
    all(x -> isfinite(x) && x >= 0.0, Bf) ||
        throw(ArgumentError("β_matrix entries must be finite and >= 0."))
    dt0 = pops[1].dt
    all(p -> p.dt == dt0, pops) ||
        throw(ArgumentError("All LocalSIRPop components in CoupledPopulationsMachine must share the same `dt` (got $([p.dt for p in pops]))."))
    # Deep-copy each LocalSIRPop so duplicate references (e.g. [p, p]) stay independent
    owned_pops = LocalSIRPop[LocalSIRPop(p.S, p.I, p.R, p.γ; dt = p.dt) for p in pops]
    return CoupledPopulationsMachine(owned_pops, Bf, 1.0, 0, 0)
end

function read_true_state(m::CoupledPopulationsMachine)
    L = length(m.pops)
    S_vec = Int[m.pops[a].S for a in 1:L]
    I_vec = Int[m.pops[a].I for a in 1:L]
    R_vec = Int[m.pops[a].R for a in 1:L]
    inc_vec = Int[m.pops[a].last_new_infections for a in 1:L]
    return (step = m.step,
            S = S_vec, I = I_vec, R = R_vec,
            counts = (S = sum(S_vec), I = sum(I_vec), R = sum(R_vec)),
            new_infections_by_pop = inc_vec,
            new_infections = m.last_new_infections,
            β_scale = m.β_scale)
end

function step_epidemic!(m::CoupledPopulationsMachine, control_action, rng::AbstractRNG)
    L = length(m.pops)
    if control_action !== nothing
        if control_action isa NamedTuple
            for k in keys(control_action)
                (k === :β_scale || k === :β_matrix) ||
                    throw(ArgumentError("Unknown control_action key :$k for CoupledPopulationsMachine; expected :β_scale or :β_matrix."))
            end
            new_scale = haskey(control_action, :β_scale) ? Float64(control_action.β_scale) : m.β_scale
            (isfinite(new_scale) && new_scale >= 0.0) ||
                throw(ArgumentError("β_scale must be finite and >= 0; got $new_scale."))
            new_B = if haskey(control_action, :β_matrix)
                Bm = Float64.(control_action.β_matrix)
                (size(Bm) == (L, L) && all(x -> isfinite(x) && x >= 0.0, Bm)) ||
                    throw(ArgumentError("β_matrix must be ($L, $L) finite nonnegative."))
                Bm
            else
                m.β_matrix
            end
            m.β_scale = new_scale
            m.β_matrix = new_B
        else
            throw(ArgumentError("Unsupported control_action type $(typeof(control_action)) for CoupledPopulationsMachine."))
        end
    end

    # Moore output phase: snapshot beginning-of-step prevalences I_b / N_b
    prev_I_frac = Float64[m.pops[b].I / m.pops[b].N for b in 1:L]
    # Wiring diagram: compute synchronous hazard inputs h_a
    h_in = Vector{Float64}(undef, L)
    @inbounds for a in 1:L
        ha = 0.0
        for b in 1:L
            ha += m.β_scale * m.β_matrix[a, b] * prev_I_frac[b]
        end
        h_in[a] = m.pops[a].dt * ha
    end

    # Synchronous local commit phase (independent Binomials given h_in)
    tot_new = 0
    for a in 1:L
        p = m.pops[a]
        p_inf = h_in[a] > 0.0 ? -expm1(-h_in[a]) : 0.0
        p_rec = p.γ > 0.0 ? -expm1(-p.γ * p.dt) : 0.0
        n_inf = (p.S > 0 && p_inf > 0.0) ? rand(rng, Binomial(p.S, min(1.0, p_inf))) : 0
        n_rec = (p.I > 0 && p_rec > 0.0) ? rand(rng, Binomial(p.I, min(1.0, p_rec))) : 0
        p.S -= n_inf
        p.I += n_inf - n_rec
        p.R += n_rec
        p.last_new_infections = n_inf
        tot_new += n_inf
    end
    m.step += 1
    m.last_new_infections = tot_new
    return m
end

# ---------------------------------------------------------------------------
# 3. Stateful Observation Channels
# ---------------------------------------------------------------------------

"""
    DelayedCaseChannel(; report_prob = 0.5, delay_weights = [1.0])

Stateful aggregate surveillance channel tracking a pending-report delay queue.
At each step `k`, true `new_infections` `Δ_k` are ascertained with
`Binomial(Δ_k, report_prob)` and allocated across reporting lags `0:(L-1)` via
`Multinomial(n_asc, delay_weights)` using separate per-step substreams for
ascertainment vs. delay allocation (so CRN comparisons varying only
`delay_weights` keep identical daily ascertainment counts). Emits today's
reported count `Y_k` and maintains the pending backlog in `read_obs_state(ch)`.
"""
mutable struct DelayedCaseChannel <: AbstractObservationChannel
    report_prob::Float64
    delay_weights::Vector{Float64}
    queue::Vector{Int}
    last_reported::Int
    last_ascertained::Int
    cumulative_reported::Int
    cumulative_ascertained::Int
    step::Int
end

function DelayedCaseChannel(; report_prob::Real = 0.5,
                            delay_weights::AbstractVector{<:Real} = [1.0])
    rp = Float64(report_prob)
    (isfinite(rp) && 0.0 <= rp <= 1.0) ||
        throw(ArgumentError("report_prob must lie in [0, 1]; got $report_prob."))
    dw = _dt_normalize_delay_weights(delay_weights)
    return DelayedCaseChannel(rp, dw, zeros(Int, length(dw)), 0, 0, 0, 0, 0)
end

function read_obs_state(ch::DelayedCaseChannel)
    return (step = ch.step,
            reported_today = ch.last_reported,
            ascertained_today = ch.last_ascertained,
            cumulative_reported = ch.cumulative_reported,
            cumulative_ascertained = ch.cumulative_ascertained,
            pending_in_queue = sum(ch.queue),
            queue = copy(ch.queue))
end

function observe_step!(ch::DelayedCaseChannel, true_snap, test_action, rng::AbstractRNG)
    Δ_raw = true_snap.new_infections
    (Δ_raw isa Integer && Δ_raw >= 0) ||
        throw(ArgumentError("DelayedCaseChannel requires non-negative integer true_snap.new_infections; got $Δ_raw."))
    Δ = Int(Δ_raw)
    # Draw fixed 2 UInt64 sub-seeds per step so ascertainment & delay RNG streams stay decoupled
    # and synchronized across CRN scenarios with different delay_weights
    rng_asc = Random.Xoshiro(rand(rng, UInt64))
    rng_del = Random.Xoshiro(rand(rng, UInt64))

    n_asc = (Δ > 0 && ch.report_prob > 0.0) ? rand(rng_asc, Binomial(Δ, ch.report_prob)) : 0
    ch.last_ascertained = n_asc
    ch.cumulative_ascertained += n_asc
    L = length(ch.delay_weights)
    if n_asc > 0
        if L == 1
            ch.queue[1] += n_asc
        else
            lags = _dt_sample_multinomial(n_asc, ch.delay_weights, rng_del)
            @inbounds for ℓ in 1:L
                ch.queue[ℓ] += lags[ℓ]
            end
        end
    end
    y_today = ch.queue[1]
    # Shift pending queue forward by 1 step
    @inbounds for ℓ in 1:(L - 1)
        ch.queue[ℓ] = ch.queue[ℓ + 1]
    end
    ch.queue[L] = 0
    ch.last_reported = y_today
    ch.cumulative_reported += y_today
    ch.step = Int(true_snap.step)
    return (step = ch.step, reported_cases = y_today)
end

"""
    IndividualTestingChannel(; sensitivity = 0.9, specificity = 0.99,
                             target = :I, turnaround_delay = 0,
                             delay_weights = nothing, drop_prob = 0.0)

Stateful individual diagnostic testing channel for `NetworkSIRMachine` with
optional fixed or stochastic lab turnaround delay and independent specimen loss.

- At step `k`, tests every node in `test_action::AbstractVector{<:Integer}`
  using the true state `true_snap.node_states[nd]` at collection step `k`.
- If `delay_weights === nothing`: fixed `turnaround_delay >= 0` (releases at `k + turnaround_delay`).
- If `delay_weights !== nothing`: normalized lag probabilities over `0:(length(delay_weights) - 1)`
  (must not be combined with `turnaround_delay > 0`).
- If `drop_prob > 0`: independent Missing-Completely-At-Random (MCAR) specimen
  dropout / inconclusive-test probability in `[0, 1]`. When `delay_weights !== nothing`
  or `drop_prob > 0`, separate per-step sub-RNG streams decouple diagnostic assay
  draws, dropout draws, and lag draws for sharp CRN counterfactuals.
- Exact conservation invariant:
  `tests_collected == results_released + pending_in_lab + specimens_dropped`.
"""
mutable struct IndividualTestingChannel <: AbstractObservationChannel
    sensitivity::Float64
    specificity::Float64
    target::Symbol
    turnaround_delay::Int
    delay_weights::Union{Nothing, Vector{Float64}}
    drop_prob::Float64
    lab_queue::Vector{Vector{Tuple{IndividualTestObs, Bool}}}  # (obs, is_positive)
    tests_collected::Int
    results_released::Int
    specimens_dropped::Int
    true_positives::Int
    false_positives::Int
    false_negatives::Int
    step::Int
    has_observed::Bool
end

function IndividualTestingChannel(; sensitivity::Real = 0.9,
                                  specificity::Real = 0.99,
                                  target::Symbol = :I,
                                  turnaround_delay::Integer = 0,
                                  delay_weights = nothing,
                                  drop_prob::Real = 0.0)
    se = Float64(sensitivity); sp = Float64(specificity)
    (isfinite(se) && 0.0 <= se <= 1.0 && isfinite(sp) && 0.0 <= sp <= 1.0) ||
        throw(ArgumentError("sensitivity and specificity must lie in [0, 1]."))
    _sp_test_pos_probs(se, sp, target)
    td = Int(turnaround_delay)
    td >= 0 || throw(ArgumentError("turnaround_delay must be >= 0; got $turnaround_delay."))
    dp = Float64(drop_prob)
    (isfinite(dp) && 0.0 <= dp <= 1.0) ||
        throw(ArgumentError("drop_prob must lie in [0, 1]; got $drop_prob."))
    dw = if delay_weights === nothing
        nothing
    else
        td == 0 || throw(ArgumentError("Specify either turnaround_delay > 0 or delay_weights, not both."))
        _dt_normalize_delay_weights(delay_weights)
    end
    q_len = dw === nothing ? (td + 1) : length(dw)
    q = [Tuple{IndividualTestObs, Bool}[] for _ in 1:q_len]
    return IndividualTestingChannel(se, sp, target, td, dw, dp, q, 0, 0, 0, 0, 0, 0, 0, false)
end

"""
    max_turnaround_delay(ch::IndividualTestingChannel) -> Int

Return the maximum strictly positive-probability specimen turnaround lag (in
discrete steps) for `ch`, ignoring any trailing zero weights in `delay_weights`.
"""
function max_turnaround_delay(ch::IndividualTestingChannel)::Int
    ch.delay_weights === nothing && return ch.turnaround_delay
    idx = findlast(>(0.0), ch.delay_weights)
    return idx === nothing ? 0 : (idx - 1)
end

function _dt_sample_categorical_lag(probs::Vector{Float64}, rng::AbstractRNG)::Int
    u = rand(rng)
    cdf = 0.0
    L = length(probs)
    @inbounds for ℓ in 1:(L - 1)
        cdf += probs[ℓ]
        u < cdf && return ℓ - 1
    end
    return L - 1
end

function read_obs_state(ch::IndividualTestingChannel)
    pending = sum(length, ch.lab_queue; init = 0)
    return (step = ch.step,
            tests_collected = ch.tests_collected,
            results_released = ch.results_released,
            pending_in_lab = pending,
            specimens_dropped = ch.specimens_dropped,
            max_delay = max_turnaround_delay(ch),
            true_positives = ch.true_positives,
            false_positives = ch.false_positives,
            false_negatives = ch.false_negatives)
end

function observe_step!(ch::IndividualTestingChannel, true_snap, test_action, rng::AbstractRNG)
    k = Int(true_snap.step)
    if ch.has_observed
        k == ch.step + 1 ||
            throw(ArgumentError("IndividualTestingChannel expects strictly sequential steps (got step $k after $(ch.step))."))
    else
        k >= 0 || throw(ArgumentError("IndividualTestingChannel requires step >= 0; got $k."))
    end
    qS, qI, qR = _sp_test_pos_probs(ch.sensitivity, ch.specificity, ch.target)
    nodes = test_action === nothing ? Int[] : Int[Int(v) for v in test_action]
    x = true_snap.node_states
    # Validate all requested test nodes atomically before mutating state or drawing RNG
    for nd in nodes
        (1 <= nd <= length(x)) || throw(BoundsError(1:length(x), nd))
    end

    ch.step = k
    ch.has_observed = true
    # Unconditional per-step decoupled sub-RNG streams guarantee exact CRN
    # coupling of diagnostic assay outcomes across any turnaround_delay,
    # delay_weights, and drop_prob (including drop_prob == 0 vs > 0).
    rng_assay = Random.Xoshiro(rand(rng, UInt64))
    rng_drop  = Random.Xoshiro(rand(rng, UInt64))
    rng_lag   = Random.Xoshiro(rand(rng, UInt64))
    for nd in nodes
        xi = x[nd]
        p_pos = xi == 0 ? qS : (xi == 1 ? qI : qR)
        is_pos = rand(rng_assay) < p_pos
        is_dropped = ch.drop_prob > 0.0 && (rand(rng_drop) < ch.drop_prob)
        lag = ch.delay_weights === nothing ? ch.turnaround_delay :
              _dt_sample_categorical_lag(ch.delay_weights, rng_lag)
        ch.tests_collected += 1
        if is_dropped
            ch.specimens_dropped += 1
            continue
        end
        is_tgt = (ch.target === :I && xi == 1) ||
                 (ch.target === :R && xi == 2) ||
                 (ch.target === :IR && xi != 0)
        if is_pos && is_tgt
            ch.true_positives += 1
        elseif is_pos && !is_tgt
            ch.false_positives += 1
        elseif !is_pos && is_tgt
            ch.false_negatives += 1
        end
        obs = IndividualTestObs(k, nd, is_pos;
                                sensitivity = ch.sensitivity,
                                specificity = ch.specificity,
                                target = ch.target)
        push!(ch.lab_queue[lag + 1], (obs, is_pos))
    end

    # Release ready batch at head of lab queue and shift queue forward
    ready = ch.lab_queue[1]
    for ℓ in 1:(length(ch.lab_queue) - 1)
        ch.lab_queue[ℓ] = ch.lab_queue[ℓ + 1]
    end
    ch.lab_queue[end] = Tuple{IndividualTestObs, Bool}[]
    ch.results_released += length(ready)

    obs_vec = IndividualTestObs[pair[1] for pair in ready]
    outcome_vec = Bool[pair[2] for pair in ready]
    pos_nodes = Int[pair[1].node for pair in ready if pair[2]]
    return (step = k, tests = obs_vec, outcomes = outcome_vec, positive_nodes = pos_nodes)
end

# ---------------------------------------------------------------------------
# 4. Belief & Control Machines (Strictly F_k^{obs}-Adapted!)
# ---------------------------------------------------------------------------

"""
    NoControlController()

Passive open-loop observer controller that records incoming observations
without emitting testing or intervention actions.
"""
mutable struct NoControlController <: AbstractBeliefController
    step::Int
    last_obs::Any
end

NoControlController() = NoControlController(0, nothing)

function assimilate_and_control!(ctrl::NoControlController, obs_y, step::Int, rng::AbstractRNG)
    ctrl.step = step
    ctrl.last_obs = obs_y
    return nothing
end

read_belief_state(ctrl::NoControlController) = (step = ctrl.step, last_obs = ctrl.last_obs)

"""
    ObservedThresholdController(; trigger_threshold, on_trigger_action,
                                release_threshold = nothing,
                                on_release_action = nothing,
                                window = 1, cooldown = 0)

Reactive closed-loop policy controller acting strictly on **observed** case
counts (`obs_y.reported_cases`), never true latent counts:
- Maintains a rolling `window`-step observed case sum.
- When inactive and rolling observed cases `>= trigger_threshold` (and cooldown
  elapsed), switches active and emits `on_trigger_action`.
- When active and `release_threshold !== nothing` and rolling observed cases
  `<= release_threshold` (and cooldown elapsed), switches inactive and emits
  `on_release_action`.
"""
mutable struct ObservedThresholdController <: AbstractBeliefController
    trigger_threshold::Int
    release_threshold::Union{Nothing, Int}
    window::Int
    cooldown::Int
    on_trigger_action::Any
    on_release_action::Any
    history::Vector{Int}
    rolling_sum::Int
    active::Bool
    total_observed::Int
    last_switch_step::Union{Nothing, Int}
    trigger_steps::Vector{Int}
    release_steps::Vector{Int}
    step::Int
end

function ObservedThresholdController(; trigger_threshold::Integer,
                                     on_trigger_action,
                                     release_threshold = nothing,
                                     on_release_action = nothing,
                                     window::Integer = 1,
                                     cooldown::Integer = 0)
    tt = Int(trigger_threshold)
    tt >= 0 || throw(ArgumentError("trigger_threshold must be >= 0."))
    rt = release_threshold === nothing ? nothing : Int(release_threshold)
    if rt !== nothing
        rt >= 0 || throw(ArgumentError("release_threshold must be >= 0."))
        rt <= tt || throw(ArgumentError("release_threshold ($rt) must be <= trigger_threshold ($tt)."))
    end
    w = Int(window); w >= 1 || throw(ArgumentError("window must be >= 1."))
    cd = Int(cooldown); cd >= 0 || throw(ArgumentError("cooldown must be >= 0."))
    return ObservedThresholdController(tt, rt, w, cd, on_trigger_action, on_release_action,
                                       Int[], 0, false, 0, nothing, Int[], Int[], 0)
end

function assimilate_and_control!(ctrl::ObservedThresholdController, obs_y, step::Int, rng::AbstractRNG)
    ctrl.step = step
    y = Int(obs_y.reported_cases)
    ctrl.total_observed += y
    push!(ctrl.history, y)
    ctrl.rolling_sum += y
    if length(ctrl.history) > ctrl.window
        ctrl.rolling_sum -= ctrl.history[end - ctrl.window]
    end
    roll = ctrl.rolling_sum
    can_switch = ctrl.last_switch_step === nothing || (step - ctrl.last_switch_step) >= ctrl.cooldown

    action = nothing
    if !ctrl.active && roll >= ctrl.trigger_threshold && can_switch
        ctrl.active = true
        ctrl.last_switch_step = step
        push!(ctrl.trigger_steps, step)
        action = ctrl.on_trigger_action
    elseif ctrl.active && ctrl.release_threshold !== nothing &&
           roll <= ctrl.release_threshold && can_switch
        ctrl.active = false
        ctrl.last_switch_step = step
        push!(ctrl.release_steps, step)
        action = ctrl.on_release_action
    end
    return action
end

function read_belief_state(ctrl::ObservedThresholdController)
    return (step = ctrl.step,
            rolling_observed = ctrl.rolling_sum,
            total_observed = ctrl.total_observed,
            control_active = ctrl.active,
            trigger_steps = copy(ctrl.trigger_steps),
            release_steps = copy(ctrl.release_steps))
end

"""
    DelayedTriageController(N; budget = 2, test_steps = nothing,
                            isolate_positive = true, exclude_isolated = true)

Lightweight non-Bayesian surveillance controller compatible with ANY lab
`turnaround_delay >= 0` in `IndividualTestingChannel`: tests `budget` random
eligible nodes at each step in `test_steps` and isolates positive nodes as soon
as their lab results are released (`obs_y.positive_nodes`).
"""
mutable struct DelayedTriageController <: AbstractBeliefController
    N::Int
    budget::Int
    test_steps::Union{Nothing, Set{Int}}
    isolate_positive::Bool
    exclude_isolated::Bool
    isolated::BitVector
    total_results::Int
    total_positives::Int
    step::Int
end

function DelayedTriageController(N::Integer;
                                 budget::Integer = 2,
                                 test_steps = nothing,
                                 isolate_positive::Bool = true,
                                 exclude_isolated::Bool = true)
    Ni = Int(N); Ni >= 1 || throw(ArgumentError("N must be >= 1."))
    B = Int(budget); B >= 0 || throw(ArgumentError("budget must be >= 0."))
    ts = test_steps === nothing ? nothing : Set{Int}(Int.(collect(test_steps)))
    return DelayedTriageController(Ni, B, ts, isolate_positive, exclude_isolated,
                                   falses(Ni), 0, 0, 0)
end

function choose_test_action(ctrl::DelayedTriageController, step::Int, rng::AbstractRNG)
    if ctrl.test_steps !== nothing && !(step in ctrl.test_steps)
        return Int[]
    end
    ctrl.budget == 0 && return Int[]
    cand = Int[i for i in 1:ctrl.N if !(ctrl.exclude_isolated && ctrl.isolated[i])]
    isempty(cand) && return Int[]
    k_pick = min(ctrl.budget, length(cand))
    perm = randperm(rng, length(cand))
    return Int[cand[perm[i]] for i in 1:k_pick]
end

function assimilate_and_control!(ctrl::DelayedTriageController, obs_y, step::Int, rng::AbstractRNG)
    ctrl.step = step
    ctrl.total_results += length(obs_y.tests)
    pos = obs_y.positive_nodes
    ctrl.total_positives += length(pos)
    if ctrl.isolate_positive && !isempty(pos)
        for nd in pos
            ctrl.isolated[nd] = true
        end
        return (isolate_nodes = copy(pos),)
    end
    return nothing
end

function read_belief_state(ctrl::DelayedTriageController)
    return (step = ctrl.step,
            isolated = copy(ctrl.isolated),
            total_results = ctrl.total_results,
            total_positives = ctrl.total_positives)
end

function _dt_apply_assumed_assay(obs_y,
                                   se::Float64, sp::Float64, tgt::Symbol)::Vector{IndividualTestObs}
    obs_vec = obs_y.tests
    if hasproperty(obs_y, :outcomes) && length(obs_y.outcomes) == length(obs_vec)
        return IndividualTestObs[
            IndividualTestObs(obs_vec[i].step, obs_vec[i].node, Bool(obs_y.outcomes[i]);
                              sensitivity = se, specificity = sp, target = tgt)
            for i in eachindex(obs_vec)
        ]
    end
    pos_set = Set{Int}(obs_y.positive_nodes)
    return IndividualTestObs[
        IndividualTestObs(o.step, o.node, o.node in pos_set;
                          sensitivity = se, specificity = sp, target = tgt)
        for o in obs_vec
    ]
end

function _dt_expire_pending!(pending::Vector{Tuple{Int, Int}}, step::Int, max_delay::Int)
    filter!(p -> (step - p[1]) <= max_delay, pending)
    return pending
end

function _dt_release_pending!(pending::Vector{Tuple{Int, Int}}, obs_vec::AbstractVector{IndividualTestObs})
    for o in obs_vec
        idx = findfirst(p -> p[1] == o.step && p[2] == o.node, pending)
        idx !== nothing && deleteat!(pending, idx)
    end
    return pending
end

function _dt_validate_isolation_policy(isolation_policy::Symbol, isolation_threshold::Real)::Float64
    (isolation_policy === :positive_on_release ||
     isolation_policy === :posterior_threshold ||
     isolation_policy === :none) ||
        throw(ArgumentError("isolation_policy must be :positive_on_release, :posterior_threshold, or :none; got :$isolation_policy."))
    th = Float64(isolation_threshold)
    (isfinite(th) && 0.0 <= th <= 1.0) ||
        throw(ArgumentError("isolation_threshold must lie in [0, 1]; got $isolation_threshold."))
    return th
end

"""
    RBPFTestIsolateController(P, rec, founders; budget = 2,
                              policy = :max_downstream_risk,
                              sensitivity = 0.9, specificity = 0.99,
                              target = :I, isolate_positive = true,
                              isolation_policy = :positive_on_release,
                              isolation_threshold = 0.5,
                              max_delay = 0, exclude_pending = false,
                              test_steps = nothing, n_particles = 128,
                              ess_threshold = 0.5, prior = nothing,
                              allow_misspecified_assay = false)

Composable `AbstractBeliefController` wrapping `OnlineRBPFSurveillance` (when
`max_delay == 0`) or `LagAwareRBPF` (when `max_delay > 0`) for real-time
risk-guided adaptive testing and isolation under zero, fixed, or stochastic
lab turnaround delays and specimen loss.

- `max_delay >= 0`: maximum lab turnaround delay supported (must be `>= max_turnaround_delay(obs)`).
- `exclude_pending`: when `true`, avoids re-testing nodes with in-flight lab
  specimens (strictly `F_{k-1}^{obs}`-adapted, auto-expiring after `max_delay` steps).
- `isolation_policy`:
  - `:positive_on_release` (default): isolates `obs_y.positive_nodes` when `isolate_positive = true`.
  - `:posterior_threshold`: isolates unisolated nodes whose current real-time
    posterior infection probability `P(X_i(k) = I | F_k^{obs}) >= isolation_threshold`.
  - `:none`: observational testing without isolation.
- By default (`allow_misspecified_assay = false`), `run_dual_trajectory` checks
  that `(sensitivity, specificity, target)` match `IndividualTestingChannel`.
"""
mutable struct RBPFTestIsolateController <: AbstractBeliefController
    filt::Union{OnlineRBPFSurveillance, LagAwareRBPF}
    budget::Int
    policy::Symbol
    sensitivity::Float64
    specificity::Float64
    target::Symbol
    isolate_positive::Bool
    isolation_policy::Symbol
    isolation_threshold::Float64
    max_delay::Int
    exclude_pending::Bool
    allow_misspecified_assay::Bool
    test_steps::Union{Nothing, Set{Int}}
    pending_swabs::Vector{Tuple{Int, Int}}
    last_ess::Float64
end

function RBPFTestIsolateController(P::AbstractMatrix{<:Real},
                                   rec::AbstractVector{<:Real},
                                   founders::AbstractVector{<:Integer};
                                   budget::Integer = 2,
                                   policy::Symbol = :max_downstream_risk,
                                   sensitivity::Real = 0.9,
                                   specificity::Real = 0.99,
                                   target::Symbol = :I,
                                   isolate_positive::Bool = true,
                                   isolation_policy::Symbol = :positive_on_release,
                                   isolation_threshold::Real = 0.5,
                                   max_delay::Integer = 0,
                                   exclude_pending::Bool = false,
                                   test_steps = nothing,
                                   n_particles::Integer = 128,
                                   ess_threshold::Real = 0.5,
                                   prior = nothing,
                                   allow_misspecified_assay::Bool = false)
    B = Int(budget); B >= 0 || throw(ArgumentError("budget must be >= 0."))
    (policy === :max_prob_I || policy === :max_entropy ||
     policy === :max_info_gain || policy === :max_downstream_risk ||
     policy === :random) || throw(ArgumentError("Unsupported RBPF policy :$policy."))
    se = Float64(sensitivity); sp = Float64(specificity)
    (isfinite(se) && 0.0 <= se <= 1.0 && isfinite(sp) && 0.0 <= sp <= 1.0) ||
        throw(ArgumentError("sensitivity and specificity must lie in [0, 1]."))
    _sp_test_pos_probs(se, sp, target)
    th = _dt_validate_isolation_policy(isolation_policy, isolation_threshold)
    md = Int(max_delay)
    md >= 0 || throw(ArgumentError("max_delay must be >= 0; got $max_delay."))
    ts = test_steps === nothing ? nothing : Set{Int}(Int.(collect(test_steps)))
    filt = md == 0 ?
           OnlineRBPFSurveillance(P, rec, founders;
                                  n_particles = n_particles,
                                  ess_threshold = ess_threshold,
                                  prior = prior) :
           LagAwareRBPF(P, rec, founders;
                        max_delay = md,
                        n_particles = n_particles,
                        ess_threshold = ess_threshold,
                        prior = prior)
    return RBPFTestIsolateController(filt, B, policy, se, sp, target,
                                     isolate_positive, isolation_policy, th,
                                     md, exclude_pending, allow_misspecified_assay,
                                     ts, Tuple{Int, Int}[], Float64(n_particles))
end

function predict_belief!(ctrl::RBPFTestIsolateController, step::Int, prev_control_action, rng::AbstractRNG)
    step > 0 && step_predict!(ctrl.filt, rng)
    return ctrl
end

function choose_test_action(ctrl::RBPFTestIsolateController, step::Int, rng::AbstractRNG)
    if ctrl.test_steps !== nothing && !(step in ctrl.test_steps)
        return Int[]
    end
    excl_iso = ctrl.isolation_policy === :posterior_threshold ||
               (ctrl.isolation_policy === :positive_on_release && ctrl.isolate_positive)
    elig = if ctrl.exclude_pending
        _dt_expire_pending!(ctrl.pending_swabs, step, ctrl.max_delay)
        pset = Set{Int}(nd for (_, nd) in ctrl.pending_swabs)
        Int[i for i in 1:ctrl.filt.N if !(i in pset) && !(excl_iso && ctrl.filt.isolated[i])]
    else
        nothing
    end
    chosen = select_next_tests(ctrl.filt, ctrl.budget;
                               policy = ctrl.policy,
                               sensitivity = ctrl.sensitivity,
                               specificity = ctrl.specificity,
                               target = ctrl.target,
                               eligible = elig,
                               exclude_isolated = excl_iso,
                               rng = rng)
    if ctrl.exclude_pending && ctrl.max_delay > 0
        for nd in chosen
            push!(ctrl.pending_swabs, (step, nd))
        end
    end
    return chosen
end

function assimilate_and_control!(ctrl::RBPFTestIsolateController, obs_y, step::Int, rng::AbstractRNG)
    obs_vec = ctrl.allow_misspecified_assay ?
              _dt_apply_assumed_assay(obs_y, ctrl.sensitivity, ctrl.specificity, ctrl.target) :
              obs_y.tests
    if ctrl.exclude_pending
        _dt_release_pending!(ctrl.pending_swabs, obs_y.tests)
        _dt_expire_pending!(ctrl.pending_swabs, step, ctrl.max_delay)
    end
    if ctrl.isolation_policy === :positive_on_release
        pos = ctrl.isolate_positive ? obs_y.positive_nodes : Int[]
        res = assimilate_tests!(ctrl.filt, obs_vec, rng; isolate_nodes = pos)
        ctrl.filt isa LagAwareRBPF && commit_finalized!(ctrl.filt, rng)
        ctrl.last_ess = ctrl.filt isa LagAwareRBPF ? ctrl.filt.last_ess : res.ess
        return isempty(pos) ? nothing : (isolate_nodes = copy(pos),)
    elseif ctrl.isolation_policy === :none
        res = assimilate_tests!(ctrl.filt, obs_vec, rng; isolate_nodes = Int[])
        ctrl.filt isa LagAwareRBPF && commit_finalized!(ctrl.filt, rng)
        ctrl.last_ess = ctrl.filt isa LagAwareRBPF ? ctrl.filt.last_ess : res.ess
        return nothing
    else
        # :posterior_threshold — evaluate real-time step-k posterior AFTER assimilating obs_y
        res = assimilate_tests!(ctrl.filt, obs_vec, rng; isolate_nodes = Int[])
        ctrl.filt isa LagAwareRBPF && commit_finalized!(ctrl.filt, rng)
        ctrl.last_ess = ctrl.filt isa LagAwareRBPF ? ctrl.filt.last_ess : res.ess
        is_collapsed = ctrl.filt isa LagAwareRBPF ? (ctrl.filt.live_filt.collapsed_at !== nothing) : res.collapsed
        if is_collapsed
            return nothing
        end
        marg = posterior_marginals(ctrl.filt)
        iso_nodes = Int[i for i in 1:ctrl.filt.N if !ctrl.filt.isolated[i] && marg.I[i] >= ctrl.isolation_threshold]
        if !isempty(iso_nodes)
            isolate_nodes!(ctrl.filt, iso_nodes)
            return (isolate_nodes = iso_nodes,)
        end
        return nothing
    end
end

function read_belief_state(ctrl::RBPFTestIsolateController)
    m = posterior_marginals(ctrl.filt)
    le = ctrl.filt isa LagAwareRBPF ? ctrl.filt.live_filt.log_evidence : ctrl.filt.log_evidence
    ca = ctrl.filt isa LagAwareRBPF ? ctrl.filt.live_filt.collapsed_at : ctrl.filt.collapsed_at
    cs = ctrl.filt isa LagAwareRBPF ? ctrl.filt.committed_step : ctrl.filt.step
    return (step = ctrl.filt.step,
            committed_step = cs,
            S = m.S, I = m.I, R = m.R,
            ess = ctrl.last_ess,
            ess_before_resampling = ctrl.last_ess,
            log_evidence = le,
            isolated = copy(ctrl.filt.isolated),
            pending_swabs = length(ctrl.pending_swabs),
            collapsed_at = ca)
end

"""
    SMC2TestIsolateController(A, founders; budget = 2,
                              policy = :max_param_info_gain,
                              p_edge_prior = (1.0, 1.0), p_rec_prior = (1.0, 1.0),
                              fixed_rec = nothing, sensitivity = 0.9,
                              specificity = 0.99, target = :I,
                              isolate_positive = true,
                              isolation_policy = :positive_on_release,
                              isolation_threshold = 0.5,
                              max_delay = 0, exclude_pending = false,
                              test_steps = nothing,
                              n_theta = 64, n_state = 24,
                              ess_theta_threshold = 0.5, rejuvenate_steps = 1,
                              prior = nothing, init_seed = 1,
                              allow_misspecified_assay = false)

Composable `AbstractBeliefController` wrapping `OnlineSMC2Surveillance` (when
`max_delay == 0`) or `LagAwareSMC2` (when `max_delay > 0`) so
`run_dual_trajectory` tracks BOTH real-time posterior state trajectories AND
online posterior parameter trajectories `(p_edge, p_rec)` under active
surveillance, including fixed or stochastic lab turnaround delays and specimen loss.
"""
mutable struct SMC2TestIsolateController <: AbstractBeliefController
    smc2::Union{OnlineSMC2Surveillance, LagAwareSMC2}
    budget::Int
    policy::Symbol
    sensitivity::Float64
    specificity::Float64
    target::Symbol
    isolate_positive::Bool
    isolation_policy::Symbol
    isolation_threshold::Float64
    max_delay::Int
    exclude_pending::Bool
    allow_misspecified_assay::Bool
    test_steps::Union{Nothing, Set{Int}}
    pending_swabs::Vector{Tuple{Int, Int}}
    last_ess_theta::Float64
end

function SMC2TestIsolateController(A::AbstractMatrix{<:Real},
                                   founders::AbstractVector{<:Integer};
                                   budget::Integer = 2,
                                   policy::Symbol = :max_param_info_gain,
                                   p_edge_prior::Tuple{Real, Real} = (1.0, 1.0),
                                   p_rec_prior::Tuple{Real, Real} = (1.0, 1.0),
                                   fixed_rec = nothing,
                                   sensitivity::Real = 0.9,
                                   specificity::Real = 0.99,
                                   target::Symbol = :I,
                                   isolate_positive::Bool = true,
                                   isolation_policy::Symbol = :positive_on_release,
                                   isolation_threshold::Real = 0.5,
                                   max_delay::Integer = 0,
                                   exclude_pending::Bool = false,
                                   test_steps = nothing,
                                   n_theta::Integer = 64,
                                   n_state::Integer = 24,
                                   ess_theta_threshold::Real = 0.5,
                                   rejuvenate_steps::Integer = 1,
                                   prior = nothing,
                                   init_seed::Integer = 1,
                                   allow_misspecified_assay::Bool = false)
    B = Int(budget); B >= 0 || throw(ArgumentError("budget must be >= 0."))
    (policy === :max_prob_I || policy === :max_entropy ||
     policy === :max_info_gain || policy === :max_param_info_gain ||
     policy === :max_downstream_risk || policy === :random) ||
        throw(ArgumentError("Unsupported SMC² policy :$policy."))
    se = Float64(sensitivity); sp = Float64(specificity)
    (isfinite(se) && 0.0 <= se <= 1.0 && isfinite(sp) && 0.0 <= sp <= 1.0) ||
        throw(ArgumentError("sensitivity and specificity must lie in [0, 1]."))
    _sp_test_pos_probs(se, sp, target)
    th = _dt_validate_isolation_policy(isolation_policy, isolation_threshold)
    md = Int(max_delay)
    md >= 0 || throw(ArgumentError("max_delay must be >= 0; got $max_delay."))
    ts = test_steps === nothing ? nothing : Set{Int}(Int.(collect(test_steps)))
    smc2 = md == 0 ?
           OnlineSMC2Surveillance(A, founders;
                                  n_theta = n_theta, n_state = n_state,
                                  p_edge_prior = p_edge_prior, p_rec_prior = p_rec_prior,
                                  fixed_rec = fixed_rec,
                                  ess_theta_threshold = ess_theta_threshold,
                                  rejuvenate_steps = rejuvenate_steps,
                                  prior = prior, seed = init_seed) :
           LagAwareSMC2(A, founders;
                        max_delay = md,
                        n_theta = n_theta, n_state = n_state,
                        p_edge_prior = p_edge_prior, p_rec_prior = p_rec_prior,
                        fixed_rec = fixed_rec,
                        ess_theta_threshold = ess_theta_threshold,
                        rejuvenate_steps = rejuvenate_steps,
                        prior = prior, seed = init_seed)
    return SMC2TestIsolateController(smc2, B, policy, se, sp, target,
                                     isolate_positive, isolation_policy, th,
                                     md, exclude_pending, allow_misspecified_assay,
                                     ts, Tuple{Int, Int}[], Float64(n_theta))
end

function predict_belief!(ctrl::SMC2TestIsolateController, step::Int, prev_control_action, rng::AbstractRNG)
    step > 0 && step_predict!(ctrl.smc2, rng)
    return ctrl
end

function choose_test_action(ctrl::SMC2TestIsolateController, step::Int, rng::AbstractRNG)
    if ctrl.test_steps !== nothing && !(step in ctrl.test_steps)
        return Int[]
    end
    excl_iso = ctrl.isolation_policy === :posterior_threshold ||
               (ctrl.isolation_policy === :positive_on_release && ctrl.isolate_positive)
    elig = if ctrl.exclude_pending
        _dt_expire_pending!(ctrl.pending_swabs, step, ctrl.max_delay)
        pset = Set{Int}(nd for (_, nd) in ctrl.pending_swabs)
        Int[i for i in 1:ctrl.smc2.N if !(i in pset) && !(excl_iso && ctrl.smc2.isolated[i])]
    else
        nothing
    end
    chosen = select_next_tests(ctrl.smc2, ctrl.budget;
                               policy = ctrl.policy,
                               sensitivity = ctrl.sensitivity,
                               specificity = ctrl.specificity,
                               target = ctrl.target,
                               eligible = elig,
                               exclude_isolated = excl_iso,
                               rng = rng)
    if ctrl.exclude_pending && ctrl.max_delay > 0
        for nd in chosen
            push!(ctrl.pending_swabs, (step, nd))
        end
    end
    return chosen
end

function assimilate_and_control!(ctrl::SMC2TestIsolateController, obs_y, step::Int, rng::AbstractRNG)
    obs_vec = ctrl.allow_misspecified_assay ?
              _dt_apply_assumed_assay(obs_y, ctrl.sensitivity, ctrl.specificity, ctrl.target) :
              obs_y.tests
    if ctrl.exclude_pending
        _dt_release_pending!(ctrl.pending_swabs, obs_y.tests)
        _dt_expire_pending!(ctrl.pending_swabs, step, ctrl.max_delay)
    end
    if ctrl.isolation_policy === :positive_on_release
        pos = ctrl.isolate_positive ? obs_y.positive_nodes : Int[]
        res = assimilate_tests!(ctrl.smc2, obs_vec, rng; isolate_nodes = pos)
        ctrl.smc2 isa LagAwareSMC2 && commit_finalized!(ctrl.smc2, rng)
        ctrl.last_ess_theta = ctrl.smc2 isa LagAwareSMC2 ? ctrl.smc2.last_ess_theta : res.ess_theta
        return isempty(pos) ? nothing : (isolate_nodes = copy(pos),)
    elseif ctrl.isolation_policy === :none
        res = assimilate_tests!(ctrl.smc2, obs_vec, rng; isolate_nodes = Int[])
        ctrl.smc2 isa LagAwareSMC2 && commit_finalized!(ctrl.smc2, rng)
        ctrl.last_ess_theta = ctrl.smc2 isa LagAwareSMC2 ? ctrl.smc2.last_ess_theta : res.ess_theta
        return nothing
    else
        res = assimilate_tests!(ctrl.smc2, obs_vec, rng; isolate_nodes = Int[])
        ctrl.smc2 isa LagAwareSMC2 && commit_finalized!(ctrl.smc2, rng)
        ctrl.last_ess_theta = ctrl.smc2 isa LagAwareSMC2 ? ctrl.smc2.last_ess_theta : res.ess_theta
        is_collapsed = ctrl.smc2 isa LagAwareSMC2 ? (ctrl.smc2.live_collapsed_at !== nothing) : res.collapsed
        if is_collapsed
            return nothing
        end
        marg = posterior_marginals(ctrl.smc2)
        iso_nodes = Int[i for i in 1:ctrl.smc2.N if !ctrl.smc2.isolated[i] && marg.I[i] >= ctrl.isolation_threshold]
        if !isempty(iso_nodes)
            isolate_nodes!(ctrl.smc2, iso_nodes)
            return (isolate_nodes = iso_nodes,)
        end
        return nothing
    end
end

function read_belief_state(ctrl::SMC2TestIsolateController)
    m = posterior_marginals(ctrl.smc2)
    p = smc2_parameter_posterior(ctrl.smc2)
    le = ctrl.smc2 isa LagAwareSMC2 ? ctrl.smc2.live_log_evidence : ctrl.smc2.log_evidence
    ca = ctrl.smc2 isa LagAwareSMC2 ? ctrl.smc2.live_collapsed_at : ctrl.smc2.collapsed_at
    cs = ctrl.smc2 isa LagAwareSMC2 ? ctrl.smc2.committed_step : ctrl.smc2.step
    return (step = ctrl.smc2.step,
            committed_step = cs,
            S = m.S, I = m.I, R = m.R,
            param_names = p.param_names,
            param_mean = p.mean,
            param_sd = p.sd,
            ess_theta = ctrl.last_ess_theta,
            ess_theta_before_resampling = ctrl.last_ess_theta,
            log_evidence = le,
            isolated = copy(ctrl.smc2.isolated),
            pending_swabs = length(ctrl.pending_swabs),
            collapsed_at = ca)
end

# ---------------------------------------------------------------------------
# 5. Compositional Wiring Harness & Keyed Surveillance Counterfactuals
# ---------------------------------------------------------------------------

function _dt_validate_composition(epi::AbstractEpidemicMachine,
                                  obs::AbstractObservationChannel,
                                  ctrl::AbstractBeliefController)
    if ctrl isa RBPFTestIsolateController || ctrl isa SMC2TestIsolateController
        if obs isa IndividualTestingChannel
            obs_md = max_turnaround_delay(obs)
            if ctrl.max_delay < obs_md
                throw(ArgumentError("$(typeof(ctrl)) has max_delay = $(ctrl.max_delay) < channel max turnaround delay $obs_md; pass `max_delay = $obs_md` (or larger) to the controller, or use DelayedTriageController."))
            end
            if !ctrl.allow_misspecified_assay &&
               (obs.sensitivity != ctrl.sensitivity ||
                obs.specificity != ctrl.specificity ||
                obs.target !== ctrl.target)
                throw(ArgumentError("Assay mismatch between IndividualTestingChannel ((sensitivity=$(obs.sensitivity), specificity=$(obs.specificity), target=:$(obs.target))) and $(typeof(ctrl)) ((sensitivity=$(ctrl.sensitivity), specificity=$(ctrl.specificity), target=:$(ctrl.target))). Align assay parameters or pass `allow_misspecified_assay = true` to the controller."))
            end
        end
        if epi isa NetworkSIRMachine
            ctrl_N = ctrl isa RBPFTestIsolateController ? ctrl.filt.N : ctrl.smc2.N
            ctrl_N == epi.N ||
                throw(ArgumentError("Population size mismatch: NetworkSIRMachine has N = $(epi.N) but $(typeof(ctrl)) has N = $ctrl_N."))
        end
    elseif ctrl isa DelayedTriageController && epi isa NetworkSIRMachine
        ctrl.N == epi.N ||
            throw(ArgumentError("Population size mismatch: NetworkSIRMachine has N = $(epi.N) but DelayedTriageController has N = $(ctrl.N)."))
    end
    return nothing
end

"""
    run_dual_trajectory(epi::AbstractEpidemicMachine,
                        obs::AbstractObservationChannel,
                        ctrl::AbstractBeliefController,
                        K::Integer;
                        epi_seed = 1, obs_seed = 1, ctrl_seed = 1) -> DualTrajectory

Wire an open latent epidemic machine `epi`, a stateful observation channel `obs`,
and a strictly `F_k^{obs}`-adapted belief/control machine `ctrl` over steps
`0:K` using three domain-separated random streams (`epi_seed`, `obs_seed`,
`ctrl_seed`).

At each step `k = 0..K`:
1. If `k > 0`: advance `epi` under `A_{k-1}` and advance `ctrl`'s belief to `k`.
2. Snapshot true state `X_k = read_true_state(epi)`.
3. Choose testing action `U_k = choose_test_action(ctrl, k, ctrl_rng)` using ONLY
   information available before step `k`'s observation (`Y_{0:k-1}`).
4. Emit `Y_k = observe_step!(obs, X_k, U_k, obs_rng)` and snapshot `O_k`.
5. Assimilate `Y_k` into `ctrl` (never exposing `X_k`!) and emit control action
   `A_k = assimilate_and_control!(ctrl, Y_k, k, ctrl_rng)` taking effect on
   step `k -> k+1`; snapshot `B_k`.
"""
function run_dual_trajectory(epi::AbstractEpidemicMachine,
                             obs::AbstractObservationChannel,
                             ctrl::AbstractBeliefController,
                             K::Integer;
                             epi_seed::Integer = 1,
                             obs_seed::Integer = 1,
                             ctrl_seed::Integer = 1)::DualTrajectory
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0; got $K."))
    _dt_validate_composition(epi, obs, ctrl)
    rng_epi  = _dt_domain_rng(:sellke_dual_epi, epi_seed)
    rng_obs  = _dt_domain_rng(:sellke_dual_obs, obs_seed)
    rng_ctrl = _dt_domain_rng(:sellke_dual_ctrl, ctrl_seed)

    n_rows = Ki + 1
    true_states = Vector{Any}(undef, n_rows)
    obs_states = Vector{Any}(undef, n_rows)
    observations = Vector{Any}(undef, n_rows)
    belief_states = Vector{Any}(undef, n_rows)
    test_actions = Vector{Any}(undef, n_rows)
    control_actions = Vector{Any}(undef, n_rows)

    prev_ctrl_action = nothing
    for k in 0:Ki
        if k > 0
            step_epidemic!(epi, prev_ctrl_action, rng_epi)
            predict_belief!(ctrl, k, prev_ctrl_action, rng_ctrl)
        end
        x_k = read_true_state(epi)
        u_k = choose_test_action(ctrl, k, rng_ctrl)
        y_k = observe_step!(obs, x_k, u_k, rng_obs)
        o_k = read_obs_state(obs)
        a_k = assimilate_and_control!(ctrl, y_k, k, rng_ctrl)
        b_k = read_belief_state(ctrl)

        row = k + 1
        true_states[row] = x_k
        obs_states[row] = o_k
        observations[row] = y_k
        belief_states[row] = b_k
        test_actions[row] = u_k
        control_actions[row] = a_k
        prev_ctrl_action = a_k
    end

    return DualTrajectory(collect(0:Ki), true_states, obs_states, observations,
                          belief_states, test_actions, control_actions,
                          Int(epi_seed), Int(obs_seed), Int(ctrl_seed))
end

"""
    compare_surveillance_counterfactuals(make_epi, scenarios, K, summary_fn;
                                         replicates = 50, base_seed = 1)

Run keyed common-random-numbers surveillance counterfactuals across a list of
`name => (make_obs, make_ctrl)` scenarios over `replicates` paired epidemics:
- For each replicate `r ∈ 1:replicates`, every scenario receives a freshly
  instantiated epidemic machine `make_epi(base_seed + r)` sharing the EXACT
  same `epi_seed = base_seed + r`, `obs_seed = base_seed + r`, and
  `ctrl_seed = base_seed + r` (domain-separated across roles, coupled across
  scenarios!).
- `summary_fn(tr::DualTrajectory) -> Real` extracts a finite scalar outcome of
  interest (e.g., final epidemic size, peak incidence, or time-to-trigger).
- Returns `(names, values, means, ses, diff_vs_first, se_diff_vs_first,
  paired_corr, replicates)`.
"""
function compare_surveillance_counterfactuals(make_epi,
                                              scenarios::AbstractVector{<:Pair},
                                              K::Integer,
                                              summary_fn;
                                              replicates::Integer = 50,
                                              base_seed::Integer = 1)
    n_sc = length(scenarios)
    n_sc >= 1 || throw(ArgumentError("scenarios must be non-empty."))
    M = Int(replicates)
    M >= 1 || throw(ArgumentError("replicates must be >= 1."))
    Ki = Int(K)
    Ki >= 0 || throw(ArgumentError("K must be >= 0."))

    names = Symbol[Symbol(p.first) for p in scenarios]
    allunique(names) || throw(ArgumentError("scenarios contains duplicate scenario names: $names."))
    vals = Matrix{Float64}(undef, M, n_sc)

    for r in 1:M
        s = Int(base_seed) + r
        for (j, sc) in enumerate(scenarios)
            make_obs, make_ctrl = sc.second
            epi  = make_epi(s)
            obs  = make_obs(s)
            ctrl = make_ctrl(s)
            tr = run_dual_trajectory(epi, obs, ctrl, Ki;
                                     epi_seed = s, obs_seed = s, ctrl_seed = s)
            v = Float64(summary_fn(tr))
            isfinite(v) ||
                throw(ArgumentError("summary_fn returned non-finite value $v for scenario :$(names[j]) at replicate $r."))
            vals[r, j] = v
        end
    end

    means = Float64[sum(@view vals[:, j]) / M for j in 1:n_sc]
    ses = if M > 1
        Float64[sqrt(sum((vals[r, j] - means[j])^2 for r in 1:M) / (M * (M - 1))) for j in 1:n_sc]
    else
        fill(NaN, n_sc)
    end

    # Compute paired differences directly first to avoid floating-point cancellation at large baselines
    diff_means = zeros(Float64, n_sc)
    diff_ses = zeros(Float64, n_sc)
    paired_corr = ones(Float64, n_sc)
    for j in 2:n_sc
        d = Float64[vals[r, j] - vals[r, 1] for r in 1:M]
        dm = sum(d) / M
        diff_means[j] = dm
        if M > 1
            diff_ses[j] = sqrt(sum((d[r] - dm)^2 for r in 1:M) / (M * (M - 1)))
            v1 = sum((vals[r, 1] - means[1])^2 for r in 1:M)
            vj = sum((vals[r, j] - means[j])^2 for r in 1:M)
            if v1 > 0.0 && vj > 0.0
                cov1j = sum((vals[r, 1] - means[1]) * (vals[r, j] - means[j]) for r in 1:M)
                paired_corr[j] = clamp(cov1j / sqrt(v1 * vj), -1.0, 1.0)
            else
                paired_corr[j] = NaN
            end
        else
            diff_ses[j] = NaN
            paired_corr[j] = NaN
        end
    end
    if M == 1
        paired_corr[1] = NaN
    end

    return (names = names, values = vals, means = means, ses = ses,
            diff_vs_first = diff_means, se_diff_vs_first = diff_ses,
            paired_corr = paired_corr, replicates = M)
end
