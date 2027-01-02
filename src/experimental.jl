# ===========================================================================
# Experimental Research Modules (Milestone 5 — Explicitly Namespaced!)
# Accessible via `Sellke.Experimental`
# ===========================================================================

module Experimental

using Distributions
using DataStructures: BinaryMinHeap
using LinearAlgebra: dot
using Random
using Roots
using SciMLBase
using SpecialFunctions: logbeta, erfc, loggamma
import ..Sellke: to_newick
using ..Sellke: AbstractSellkeNoise, SellkeNoise, SplitSellkeNoise,
                SellkeProblem, SellkeDiscrete, DiscreteSimulationState,
                ScheduledIntervention, InterventionAtom, AbstractInterventionEffect, SetEffect,
                start_discrete, advance_to!, schedule_effect!,
                LineageAtom, LineageRule, parse_lineage_reaction, _lineage_rule_expr,
                _escape_newick_label, _write_newick_bl!, _write_newick_host!,
                LANE_Q_IND, LANE_DWELL,
                LANE_MARK_BIRTH, LANE_MARK_DEATH_INTRINSIC, LANE_MARK_DEATH_CROWDING,
                LANE_MARK_MUTATION, LANE_MARK_SEGREGATION, LANE_MARK_MATE,
                LANE_MARK_ENV, LANE_MARK_OBS,
                LineageKey, founder_lineage_key, child_lineage_key,
                philox4x64_10, draw_uniform, draw_exp, draw_normal, draw_dwell,
                _balance_lowrank_factors

export LowRankMixing, lowrank_final_size,
       DSASpec, dsa_survival_curve, dsa_loglikelihood,
       AbstractMarkedClockStructure, SeparableClock, GeneralClock,
       AbstractMarkedSolver, MarkedScanSolver, MarkedHeapSolver,
       IndividualRecord, founder_individual, MarkedDraws,
       draw_mutation_normal, draw_mutation_uniform,
       draw_segregation_normal, draw_segregation_uniform,
       draw_mate_uniform, draw_env_uniform, draw_obs_uniform,
       MarkedPopulationState, living_individuals_sorted,
       MarkedAction, ActionContext, set_environment!, introduce!, cull!,
       EventRecord, PedigreeEdge,
       AbstractIntrinsicHazard, ConstantHazard, PiecewiseLinearOptimum,
       ramp_hold_optimum, QuadraticRampHazard,
       hazard_integral, hazard_knots, invert_hazard,
       birth_hazard_integral, invert_birth_hazard,
       crowding_hazard_integral, invert_crowding_hazard,
       ConstantBirthRate, LinearCrowdingRate, ZeroCrowdingRate,
       MarkedRule, MarkedRuleSet, @marked_rules,
       MarkedPopulationProblem, SupportReport, supports,
       MarkedPopulationSolution,
       to_newick, offspring_counts, pedigree_summary,
       # State-probability solvers, Sharkey closures, Cutset-DMP & RBPF
       SharkeySolution,
       sharkey_node_ode, sharkey_pair_ode,
       sharkey_discrete_node, sharkey_discrete_dmp,
       sharkey_bias_audit, sharkey_ct_bias_audit,
       ForwardSIR, CTForwardSIR,
       state_probabilities, advance_state!, advance_ct_to!,
       forward_sir_estimate, ct_forward_sir_estimate, plain_discrete_sir_estimate,
       find_ancestral_cutset, cutset_dmp_estimate,
       IndividualTestObs, RBPFResult,
       rbpf_filter, bootstrap_sir_filter,
       exact_discrete_sir_states, exact_discrete_hmm_filter,
       # ADR-013 follow-ups: exact PMMH & online adaptive targeted testing
       RBPFPMMHResult, rbpf_pmmh, rbpf_pmmh_sir,
       OnlineRBPFSurveillance, isolate_nodes!, step_predict!, assimilate_tests!,
       posterior_marginals, node_risk_scores, select_next_tests,
       AdaptiveTestingResult, simulate_adaptive_testing,
       # ADR-013 inference extensions: Erlang SEIR RBPF, Correlated PMMH & Online SMC²
       StageTestObs, ForwardSEIR, RBPFSEIRResult,
       rbpf_seir_filter, exact_discrete_seir_hmm_filter,
       correlated_rbpf_pmmh, correlated_rbpf_pmmh_sir,
       OnlineSMC2Surveillance, smc2_parameter_posterior,
       # ADR-014: Compositional dual trajectories (true + observed/belief open machines)
       AbstractEpidemicMachine, AbstractObservationChannel, AbstractBeliefController,
       DualTrajectory,
       read_true_state, step_epidemic!, read_obs_state, observe_step!,
       predict_belief!, choose_test_action, assimilate_and_control!, read_belief_state,
       SellkeDiscreteMachine, NetworkSIRMachine, LocalSIRPop, CoupledPopulationsMachine,
       DelayedCaseChannel, IndividualTestingChannel, max_turnaround_delay,
       NoControlController, ObservedThresholdController, DelayedTriageController,
       RBPFTestIsolateController, SMC2TestIsolateController,
       LagAwareRBPF, LagAwareSMC2, commit_finalized!,
       run_dual_trajectory, compare_surveillance_counterfactuals,
       # Differentiable continuous-time ABMs: unified saltation + cavity-plateau SPA,
       # multi-clock adaptive isolation, linear-time suffix saltation & banded bridge
       NetworkSellkeABM, HazardPlateau, NetworkABMTrajectory,
       simulate_network_sellke_abm, network_saltation_reverse_sweep,
       network_saltation_plateau_gradient,
       MultiClockIsolationABM, MultiClockTrajectory,
       simulate_multiclock_isolation_abm, multiclock_isolation_gradient,
       wellmixed_saltation_linear_adjoint, sellke_bridge_banded_and_adjoint,
       # Differentiable Bayesian inference: TM-HMC/NUTS, Rényi-Saltation NUTS & ADVI
       AbstractSellkePosterior,
       ClusterOutbreak, SellkeBridgePosterior, SellkeSaltationPosterior,
       posterior_dim, logdensity_and_gradient, simulate_renyi_windowed_burden,
       effective_sample_size, split_rhat, vehtari_rhat,
       SellkeMCMCResult, sellke_hmc, sellke_nuts, sellke_rwmh,
       SellkeADVIResult, sellke_advi, sellke_network_abm_advi,
       # Smooth time-series & removal-time Sellke Bayesian inference
       TimeSeriesOutbreak, SellkeTimeIndexedBridgePosterior,
       simulate_time_indexed_outbreak,
       RemovalTimeOutbreak, SellkeSmoothHazardPosterior,
       simulate_smooth_hazard_outbreak,
       # 1. Structured continuous-time SEIR, asymmetric C^1 shedding & interval-censored removals
       StructuredSEIROutbreak, SellkeStructuredSEIRPosterior,
       simulate_structured_seir_outbreak,
       # 2. Scalable delayed, right-truncated & imperfectly reported multi-lag time series
       DelayedTimeSeriesOutbreak, SellkeDelayedBridgePosterior,
       simulate_delayed_outbreak,
       # 3. Ecosystem interop, fast L-BFGS MAP, Laplace approximation & warm-started NUTS
       SellkeMAPResult, sellke_map,
       SellkeLaplaceResult, sellke_laplace, sample_laplace,
       sellke_warmstart_nuts,
       # 4. Differentiable stochastic epidemic optimal control & vaccine allocation
       sellke_bridge_risk_and_grad, CohortControlSpec, optimize_vaccine_allocation,
       NPIScenario, npi_schedule_objective_and_grad, optimize_npi_schedule,
       # 5. Composable autodiff primitives (ChainRulesCore / ForwardDiff) &
       #    covariate / hierarchical multi-outbreak posteriors
       sellke_finalsize_loglik_and_grad, sellke_timeseries_loglik_and_grad,
       sellke_hmm_loglik_and_grad,
       sellke_finalsize_loglik, sellke_finalsize_risk,
       sellke_timeseries_loglik, sellke_hmm_loglik,
       sellke_npi_objective, sellke_posterior_logdensity,
       SellkeCovariateTimeSeriesPosterior, SellkeHierarchicalTimeSeriesPosterior,
       # 6. Implicit-differentiation Laplace marginalization for large-S0 partially observed epidemics
       SellkeLaplaceMarginalPosterior, laplace_marginal_loglik_and_grad,
       # 7. Multi-wave Erlang-waning SIRS & multi-strain competing-risk cross-immunity bridges
       simulate_sirs_outbreak, SellkeSIRSBridgePosterior,
       MultiStrainOutbreak, simulate_multistrain_outbreak, SellkeMultiStrainBridgePosterior

# ---------------------------------------------------------------------------
# 1. Low-Rank Separable Geometric Clocks (w_i' * H(t) >= Q_i in R^R)
# ---------------------------------------------------------------------------

"""
    LowRankMixing(W_sus::Matrix{Float64}, W_inf::Matrix{Float64})

Experimental rank-`R` separable mixing structure for `N` individuals:
- `W_sus` (`N × R`, nonnegative): susceptibility factor loadings `w_{ir}`
- `W_inf` (`N × R`, nonnegative): infectivity factor loadings `v_{jr}`
Individual `i` accumulates cumulative hazard `A_i(t) = ∑_{r=1}^R w_{ir} H_r(t)`
and becomes infected when the hyperplane condition `w_i' H(t) >= Q_i` is crossed.
"""
struct LowRankMixing
    N::Int
    R::Int
    W_sus::Matrix{Float64}
    W_inf::Matrix{Float64}
    function LowRankMixing(W_sus::AbstractMatrix{<:Real}, W_inf::AbstractMatrix{<:Real})
        N1, R1 = size(W_sus)
        N2, R2 = size(W_inf)
        (N1 == N2 && R1 == R2 && N1 >= 1 && R1 >= 1) ||
            throw(ArgumentError("W_sus and W_inf must have matching (N, R) dimensions."))
        Ws = Float64.(W_sus)
        Wi = Float64.(W_inf)
        (all(x -> isfinite(x) && x >= 0.0, Ws) && all(x -> isfinite(x) && x >= 0.0, Wi)) ||
            throw(ArgumentError("LowRankMixing loadings must be finite and non-negative."))
        return new(N1, R1, Ws, Wi)
    end
end

"""
    lowrank_final_size(lr::LowRankMixing, initial_infected::Vector{Int},
                       dwell_dist::UnivariateDistribution;
                       noise::AbstractSellkeNoise = SellkeNoise(1, 1))

Exact least-closure final size for a rank-`R` separable Sellke epidemic:
each infected individual `j` contributes `ΔH_r = v_{jr} * τ_j` to shared hazard
coordinates `H ∈ R^R`; susceptible `i` is infected once `∑_r W_sus[i, r] * H_r >= Q_i`.
"""
function lowrank_final_size(lr::LowRankMixing,
                            initial_infected::AbstractVector{<:Integer},
                            dwell_dist::UnivariateDistribution;
                            noise::AbstractSellkeNoise = SellkeNoise(1, 1))
    N, R = lr.N, lr.R
    allunique(initial_infected) ||
        throw(ArgumentError("`initial_infected` contains duplicate indices."))
    W_sus, W_inf, col_shifts = _balance_lowrank_factors(lr.W_sus, lr.W_inf)
    infected = falses(N)
    Q = [draw_exp(noise, LANE_Q_IND, 1, 0, i) for i in 1:N]

    H_val = zeros(Float64, R)
    H_exp = zeros(Int, R)
    @inline function _add_scaled_h!(hv::Vector{Float64}, he::Vector{Int}, r::Int, w::Float64, τ::Float64)
        (w > 0.0 && τ > 0.0) || return nothing
        isinf(hv[r]) && return nothing
        if isinf(w) || isinf(τ)
            hv[r] = Inf
            he[r] = 0
            return nothing
        end
        mw, ew = frexp(w)
        mτ, eτ = frexp(τ)
        mp, ep = frexp(mw * mτ)
        e_new = ew + eτ + ep
        if hv[r] == 0.0
            hv[r] = mp
            he[r] = e_new
        elseif e_new >= he[r]
            sh = he[r] - e_new
            s = mp + (sh >= -1074 ? ldexp(hv[r], sh) : 0.0)
            ms, es = frexp(s)
            hv[r] = ms
            he[r] = e_new + es
        else
            sh = e_new - he[r]
            s = hv[r] + (sh >= -1074 ? ldexp(mp, sh) : 0.0)
            ms, es = frexp(s)
            hv[r] = ms
            he[r] = he[r] + es
        end
        return nothing
    end

    for j in initial_infected
        (1 <= j <= N) || throw(ArgumentError("Initial infected index $j out of 1:$N."))
        infected[j] = true
        τ = draw_dwell(noise, dwell_dist, UInt64(j), 0, 1)
        @inbounds for r in 1:R
            w = W_inf[j, r]
            if w != 0.0
                _add_scaled_h!(H_val, H_exp, r, w, τ)
            end
        end
    end

    n_init = count(infected)
    changed = true
    while changed
        changed = false
        for i in 1:N
            infected[i] && continue
            pressure = 0.0
            @inbounds for r in 1:R
                w = W_sus[i, r]
                hr = H_val[r]
                if w != 0.0 && hr != 0.0
                    mw, ew = frexp(w)
                    pressure += ldexp(mw * hr, ew + H_exp[r])
                end
            end
            if pressure >= Q[i]
                infected[i] = true
                changed = true
                τ = draw_dwell(noise, dwell_dist, UInt64(i), 0, 1)
                @inbounds for r in 1:R
                    w = W_inf[i, r]
                    if w != 0.0
                        _add_scaled_h!(H_val, H_exp, r, w, τ)
                    end
                end
            end
        end
    end

    total_inf = count(infected)
    H_out = Float64[H_val[r] == 0.0 ? 0.0 : (isinf(H_val[r]) ? Inf : ldexp(H_val[r], H_exp[r] + col_shifts[r])) for r in 1:R]
    return (final_size = total_inf - n_init,
            total_ever_infected = total_inf,
            infected_mask = infected,
            hazard_coords = H_out)
end

# ---------------------------------------------------------------------------
# 2. Mean-Field Dynamic Survival Analysis (DSA — KhudaBukhsh et al. 2020–2023)
# ---------------------------------------------------------------------------

"""
    DSASpec(β::Float64, γ::Float64, ρ::Float64)

Mean-field Dynamic Survival Analysis (DSA) SIR specification:
- `β`: transmission rate
- `γ`: recovery rate
- `ρ`: initial infected-to-susceptible ratio `I(0) / S(0)`
"""
struct DSASpec
    β::Float64
    γ::Float64
    ρ::Float64
    function DSASpec(β::Real, γ::Real, ρ::Real)
        b, g, r = Float64(β), Float64(γ), Float64(ρ)
        (isfinite(b) && isfinite(g) && isfinite(r) && b >= 0.0 && g > 0.0 && r > 0.0) ||
            throw(ArgumentError("DSASpec requires finite β >= 0, γ > 0, ρ > 0."))
        return new(b, g, r)
    end
end

function _dsa_survival_curve_internal(spec::DSASpec, t_grid::AbstractVector{<:Real};
                                      dt_max::Float64 = 1e-3)
    (isfinite(dt_max) && dt_max > 0.0) ||
        throw(ArgumentError("dt_max must be finite and > 0; got $dt_max."))
    ts = Float64.(t_grid)
    (!isempty(ts) && all(isfinite, ts) && issorted(ts) && ts[1] >= 0.0) ||
        throw(ArgumentError("t_grid must be non-empty, finite, sorted, and >= 0."))
    if ts[end] > 0.0 && ts[end] + dt_max <= ts[end]
        throw(ArgumentError("dsa_survival_curve dt_max=$dt_max is below floating-point ulp at t_grid[end]=$(ts[end]); use a larger dt_max or smaller time horizon."))
    end

    β, γ = spec.β, spec.γ
    H = 0.0
    logI = log(spec.ρ)
    t = 0.0

    S_out = Vector{Float64}(undef, length(ts))
    I_out = Vector{Float64}(undef, length(ts))
    H_out = Vector{Float64}(undef, length(ts))
    logH_out = Vector{Float64}(undef, length(ts))
    f_out = Vector{Float64}(undef, length(ts))
    logf_out = Vector{Float64}(undef, length(ts))

    @inline function _dsa_logaddexp(a::Float64, b::Float64)::Float64
        a == -Inf && return b
        b == -Inf && return a
        return a >= b ? (a + log1p(exp(b - a))) : (b + log1p(exp(a - b)))
    end
    log_β = β > 0.0 ? log(β) : -Inf
    logH = -Inf

    # Propagate (H, logI, logH) directly: S(t) = exp(-H(t)), dH/dt = β*exp(logI), d(logI)/dt = β*exp(-H) - γ.
    # R25-M31: Parallel log-space logH accumulation preserves finite conditional densities when β*I underflows Float64.
    @inline function rk4_log(h_cum, li, lH, h)
        i1 = exp(li);                 s1 = exp(-h_cum)
        k1h = β * i1;                 k1li = β * s1 - γ
        h2 = h_cum + 0.5 * (h * k1h); li2 = li + 0.5 * (h * k1li)
        i2 = exp(li2);                s2 = exp(-h2)
        k2h = β * i2;                 k2li = β * s2 - γ
        h3 = h_cum + 0.5 * (h * k2h); li3 = li + 0.5 * (h * k2li)
        i3 = exp(li3);                s3 = exp(-h3)
        k3h = β * i3;                 k3li = β * s3 - γ
        h4 = h_cum + h * k3h;         li4 = li + h * k3li
        i4 = exp(li4);                s4 = exp(-h4)
        k4h = β * i4;                 k4li = β * s4 - γ
        h_new = h_cum + (h * k1h) / 6.0 + (h * k2h) / 3.0 + (h * k3h) / 3.0 + (h * k4h) / 6.0
        li_new = li + (h * k1li) / 6.0 + (h * k2li) / 3.0 + (h * k3li) / 3.0 + (h * k4li) / 6.0
        lH_new = if β > 0.0 && h > 0.0
            l2 = log(2.0)
            l_sum = _dsa_logaddexp(_dsa_logaddexp(li, li2 + l2), _dsa_logaddexp(li3 + l2, li4))
            log_dH = log(h) - log(6.0) + log_β + l_sum
            _dsa_logaddexp(lH, log_dH)
        else
            lH
        end
        return (h_new, li_new, lH_new)
    end

    # Adaptive RK4 with step-doubling error & physical-bounds rejection
    h_cur = dt_max
    tol_abs = 1e-9
    for (idx, t_target) in enumerate(ts)
        while t < t_target
            rem = t_target - t
            h = min(h_cur, dt_max, rem)
            I_now = exp(logI)
            S_now = exp(-H)
            _sp2 = parentmodule(@__MODULE__)._lr_safe_prod2
            h_rate = _sp2(h, β) * (S_now + I_now) + _sp2(h, γ)
            if !isfinite(h_rate) || h_rate > 0.25
                if isfinite(h_rate) && h_rate > 0.0
                    h = min(h, h * (0.25 / h_rate))
                else
                    h = min(h, 0.25 / max(β, γ))
                end
            end
            accepted = false
            h_acc = H; li_acc = logI; lH_acc = logH
            while !accepted
                if !(isfinite(h) && h > 0.0) || (t + h <= t)
                    throw(ArgumentError("dsa_survival_curve step size underflowed at t=$t (dt_max=$dt_max, t_target=$t_target); use a smaller time range or larger dt_max."))
                end
                h1, li1, lH1 = rk4_log(H, logI, logH, h)
                h_half = 0.5 * h
                if h_half == 0.0
                    valid_phys = isfinite(h1) && isfinite(li1) && h1 >= H - 1e-9
                    if valid_phys
                        h_acc = max(H, h1); li_acc = li1; lH_acc = lH1
                        accepted = true
                        continue
                    end
                    throw(ArgumentError("dsa_survival_curve step size underflowed at t=$t (dt_max=$dt_max, t_target=$t_target); use a smaller time range or larger dt_max."))
                end
                hm, lim, lHm = rk4_log(H, logI, logH, h_half)
                h2, li2, lH2 = rk4_log(hm, lim, lHm, h_half)
                valid_phys = isfinite(h1) && isfinite(li1) &&
                             isfinite(h2) && isfinite(li2) &&
                             h2 >= H - 1e-9
                err = valid_phys ? max(abs(h2 - h1) / max(1.0, abs(h2)),
                                       abs(exp(-h2) - exp(-h1)),
                                       abs(li2 - li1) / max(1.0, abs(li2)),
                                       abs(exp(li2) - exp(li1)) / max(1.0, I_now),
                                       (isfinite(lH1) && isfinite(lH2)) ? abs(lH2 - lH1) / max(1.0, abs(lH2)) : 0.0) : Inf
                if valid_phys && err <= tol_abs
                    h_acc = max(H, h2)
                    li_acc = li2
                    lH_acc = lH2
                    accepted = true
                    if h < rem
                        if err < 0.05 * tol_abs && h < dt_max
                            h_cur = min(dt_max, 1.5 * h)
                        else
                            h_cur = min(dt_max, h)
                        end
                    end
                else
                    h *= 0.5
                end
            end
            H, logI, logH = h_acc, li_acc, lH_acc
            t = (h == rem) ? t_target : (t + h)
        end
        S_cur = exp(-H)
        I_cur = exp(logI)
        S_out[idx] = S_cur
        I_out[idx] = I_cur
        H_out[idx] = H
        logH_out[idx] = logH
        logf_val = β > 0.0 ? (log_β - H + logI) : -Inf
        logf_out[idx] = logf_val
        f_out[idx] = β > 0.0 ? exp(logf_val) : 0.0
    end

    return (t = ts, S = S_out, I = I_out, cum_hazard = H_out, log_cum_hazard = logH_out,
            infection_density = f_out, log_infection_density = logf_out)
end

"""
    dsa_survival_curve(spec::DSASpec, t_grid::AbstractVector{<:Real}; dt_max = 1e-3)

Compute the exact mean-field DSA susceptible survival curve `S(t)` and infection
density `f_T(t) = -dS/dt = β * S(t) * I(t)` on `t_grid` via RK4 integration of the
limiting Sellke survival ODE:
`dS/dt = -β S I`, `dI/dt = β S I - γ I` with `S(0) = 1`, `I(0) = ρ`.
"""
function dsa_survival_curve(spec::DSASpec, t_grid::AbstractVector{<:Real};
                            dt_max::Float64 = 1e-3)
    res = _dsa_survival_curve_internal(spec, t_grid; dt_max = dt_max)
    return (t = res.t, S = res.S, I = res.I, cum_hazard = res.cum_hazard, infection_density = res.infection_density)
end

"""
    dsa_loglikelihood(spec::DSASpec, infection_times::AbstractVector{<:Real}, T_obs::Real) -> Float64

KhudaBukhsh et al. (2020) mean-field Dynamic Survival Analysis (DSA) conditional
log-likelihood for observed infection times `0 < t_1 <= ... <= t_k <= T_obs`:
`ℓ_DSA(β, γ, ρ) = ∑_{i=1}^k log( f_T(t_i) / (1 - S(T_obs)) )`.
"""
function dsa_loglikelihood(spec::DSASpec,
                           infection_times::AbstractVector{<:Real},
                           T_obs::Real)::Float64
    T = Float64(T_obs)
    (isfinite(T) && T > 0.0) ||
        throw(ArgumentError("T_obs must be finite and > 0; got $T_obs."))
    times = sort(Float64.(infection_times))
    all(t -> isfinite(t) && 0.0 < t <= T, times) ||
        throw(ArgumentError("All infection times must be finite and satisfy 0 < t_i <= T_obs."))
    isempty(times) && return 0.0
    grid = vcat(times, Float64[T])
    res = _dsa_survival_curve_internal(spec, grid)
    # Use -expm1(-H(T)) for normal H(T), falling back to log_cum_hazard when H(T) underflows Float64
    H_end = res.cum_hazard[end]
    log_τ_T = if H_end > 1e-12
        log(-expm1(-H_end))
    else
        lH_end = res.log_cum_hazard[end]
        isfinite(lH_end) ? lH_end : -Inf
    end
    isfinite(log_τ_T) || return -Inf
    ll = 0.0
    for i in eachindex(times)
        lfi = res.log_infection_density[i]
        isfinite(lfi) || return -Inf
        ll += lfi - log_τ_T
    end
    return ll
end

include("marked_events.jl")
include("solvers/marked_individual.jl")
include("state_probabilities.jl")
include("state_probabilities_followup.jl")
include("state_probabilities_extensions.jl")
include("lag_aware_surveillance.jl")
include("dual_trajectories.jl")
include("differentiable_abm.jl")
include("differentiable_inference.jl")
include("differentiable_timeseries_inference.jl")
include("differentiable_structured_seir.jl")
include("differentiable_delayed_timeseries.jl")
include("differentiable_ecosystem_interop.jl")
include("differentiable_optimal_control.jl")
include("differentiable_composable_ad.jl")
include("differentiable_laplace_marginal.jl")
include("differentiable_sirs_multistrain.jl")

end # module Experimental
