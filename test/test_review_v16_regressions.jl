using Test
using Sellke
using Catalyst
using Distributions
using JumpProcesses
using Random
using SciMLBase
using Statistics

# Dual number mimicking ForwardDiff.Dual's exact lexicographical ordering (Dual(0, 1) > Dual(0, 0) == true!)
struct _R16Dual <: Real
    v::Float64
    d::Float64
end
_R16Dual(x::Real) = _R16Dual(Float64(x), 0.0)
_R16Dual(x::_R16Dual) = x
Base.float(x::_R16Dual) = x
Base.promote_rule(::Type{_R16Dual}, ::Type{<:Real}) = _R16Dual
Base.convert(::Type{_R16Dual}, x::Real) = _R16Dual(Float64(x), 0.0)
Base.convert(::Type{_R16Dual}, x::_R16Dual) = x
Base.zero(::Type{_R16Dual}) = _R16Dual(0.0, 0.0)
Base.one(::Type{_R16Dual}) = _R16Dual(1.0, 0.0)
Base.isfinite(x::_R16Dual) = isfinite(x.v)
Base.iszero(x::_R16Dual) = x.v == 0.0 && x.d == 0.0
Base.:(==)(a::_R16Dual, b::_R16Dual) = a.v == b.v && a.d == b.d
Base.:(<)(a::_R16Dual, b::_R16Dual) = a.v < b.v || (a.v == b.v && a.d < b.d)
Base.:(<=)(a::_R16Dual, b::_R16Dual) = a < b || a == b
Base.:(+)(a::_R16Dual, b::_R16Dual) = _R16Dual(a.v + b.v, a.d + b.d)
Base.:(-)(a::_R16Dual) = _R16Dual(-a.v, -a.d)
Base.:(-)(a::_R16Dual, b::_R16Dual) = _R16Dual(a.v - b.v, a.d - b.d)
Base.:(*)(a::_R16Dual, b::_R16Dual) = _R16Dual(a.v * b.v, a.d * b.v + a.v * b.d)
Base.:(/)(a::_R16Dual, b::_R16Dual) = _R16Dual(a.v / b.v, (a.d * b.v - a.v * b.d) / (b.v * b.v))
Base.:(^)(a::_R16Dual, p::Real) = _R16Dual(a.v^p, p * a.v^(p - 1) * a.d)
Base.sqrt(a::_R16Dual) = (s = sqrt(a.v); _R16Dual(s, a.d / (2 * s)))
Base.exp(a::_R16Dual) = (e = exp(a.v); _R16Dual(e, e * a.d))
Base.log(a::_R16Dual) = _R16Dual(log(a.v), a.d / a.v)
Base.log1p(a::_R16Dual) = _R16Dual(log1p(a.v), a.d / (1.0 + a.v))
Base.expm1(a::_R16Dual) = _R16Dual(expm1(a.v), exp(a.v) * a.d)
Base.abs(a::_R16Dual) = a.v < 0 ? -a : a
Sellke._primal_f64(x::_R16Dual) = x.v

@testset "Review v16 Regressions" begin
    @testset "R16-C1: SellkeHybrid :entry with [infectivity] and @infectivity" begin
        rn = @sellke_network begin
            @species I(t) [infectivity = Gamma(0.5, 2.0)]
            ε, ∅ --> I
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 30, :I => 0, :R => 0], (0.0, 15.0),
                             [:ε => 0.5, :β => 0.6, :γ => 0.2, :N => 30.0]; seed = 1601)
        sol = solve(prob, SellkeHybrid())
        @test sol.retcode == SciMLBase.ReturnCode.Success
        @test sol[:I][end] + sol[:R][end] > 0
    end

    @testset "R16-C2 & R16-M10: SellkeDiscrete :probability partial final step & boundary zero-duration drains" begin
        rn = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(5.0), I --> R
        end
        prob = SellkeProblem(rn, [:S => 0, :I => 1, :R => 0], (0.0, 0.5), [:β => 0.1]; seed = 1)
        sol_sa = solve(prob, SellkeDiscrete(dt = 1.0, hazard_mode = :probability); saveat = [0.5])
        @test sol_sa.t == [0.5]
        @test sol_sa[:I] == [1]

        sol_full = solve(prob, SellkeDiscrete(dt = 1.0, hazard_mode = :probability))
        @test sol_full.t == [0.0, 0.5]
        @test isapprox(sol_full.severity[:I], 0.5; atol = 1e-12)

        # Zero-duration founder exit at t0 and zero-length horizon
        rn_z = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(0.0), I --> R
        end
        pz = SellkeProblem(rn_z, [:S => 0, :I => 1, :R => 0], (0.0, 1.0), [:β => 0.1]; seed = 1)
        sz = solve(pz, SellkeDiscrete(dt = 1.0); saveat = [0.0, 0.5, 1.0], save_events = true)
        @test sz[:I] == [0, 0, 0]
        @test sz[:R] == [1, 1, 1]

        pz0 = SellkeProblem(rn_z, [:S => 0, :I => 1, :R => 0], (0.0, 0.0), [:β => 0.1]; seed = 1)
        sz0 = solve(pz0, SellkeDiscrete(dt = 1.0))
        @test sz0[:I][end] == 0 && sz0[:R][end] == 1

        # Terminal pulse with Dirac(0.0) drained before final record
        iv_term = ScheduledIntervention(1.0, Pair[]; state_pulses = [StatePulse(:add, nothing, :I, 1, false)])
        pzt = SellkeProblem(rn_z, [:S => 0, :I => 0, :R => 0], (0.0, 1.0), [:β => 0.1];
                            interventions = [iv_term], seed = 1)
        szt = solve(pzt, SellkeDiscrete(dt = 1.0))
        @test szt[:I][end] == 0 && szt[:R][end] == 1
    end

    @testset "R16-C3: SellkeDiscrete network zero-duration drain (:probability & SIRS)" begin
        rn_net = @sellke_network begin
            β, S + I --> E + I
            ~ Dirac(0.0), E --> I
            ~ Dirac(5.0), I --> R
        end
        p_net = SellkeProblem(rn_net, [:S => 1, :E => 0, :I => 1, :R => 0], (0.0, 1.0), [:β => 1.0]; seed = 1)
        sol_net = solve(p_net, SellkeDiscrete(dt = 1.0, hazard_mode = :probability,
                                              contact = complete_network(2; weight = 1.0),
                                              initial_infected = [1]))
        @test sol_net.retcode == SciMLBase.ReturnCode.Success
        @test sol_net[:S][end] == 0 && sol_net[:E][end] == 0 && sol_net[:I][end] == 2
    end

    @testset "R16-C4 & R16-M17: _prior_interval_mass_and_sample LocationScale, Censored, extreme tail" begin
        w, s = Sellke._prior_interval_mass_and_sample(LocationScale(0.1, 0.2, Poisson(3.0)), 0.0, 1.0, 0.5)
        @test w > 0.0 && 0.0 <= s < 1.0

        # Negative scale LocationScale discrete
        wn, sn = Sellke._prior_interval_mass_and_sample(1.0 + (-0.2) * Binomial(2, 0.5), 0.7, 1.1, 0.5)
        @test isapprox(wn, 0.75; atol = 1e-12)
        @test 0.7 <= sn < 1.1

        # Censored continuous prior retains boundary atom at inclusive lower endpoint [0, Inf)
        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        rb = rao_blackwell_posterior(sir, [:S => 1, :I => 0, :R => 0], [:β => 0.5, :γ => 1.0],
                                     0, censored(Normal(), lower = 0.0), 1; seed = 1)
        @test isapprox(rb.evidence_mean, 1.0; atol = 1e-12)

        # Extreme-tail discrete prior (no infinite loop / InexactError)
        wg, sg = Sellke._prior_interval_mass_and_sample(Geometric(1e-20), 1e17, Inf, 0.5)
        @test isfinite(wg) && (wg == 0.0 || sg >= 1e17)
    end

    @testset "R16-H1, R16-H2, R16-H3: CHV/Thinning driven [infectivity], pruned class_idx, StatePulse" begin
        # R16-H1: CHVInversion with driven [infectivity = Dirac(0.0)]
        rn_h1 = @sellke_network begin
            @species I(t) [infectivity = Dirac(0.0)]
            β, S + I --> 2I
            ν, S --> V
            γ / (1 + I), I --> R
        end
        p_h1 = SellkeProblem(rn_h1, [:S => 10, :I => 2, :V => 0, :R => 0], (0.0, 5.0),
                             [:β => 5.0, :ν => 0.1, :γ => 0.5]; seed = 1602)
        sol_chv = solve(p_h1, SellkeHybrid(CHVInversion()))
        @test sol_chv[:R][end] + sol_chv[:I][end] == 2  # zero secondary infections!

        # R16-H2: Pruned earlier driven class + threshold + parameter intervention
        rn_h2 = @sellke_network begin
            β1 / N, S1 + I --> 2I
            (β2 / N, ~ Gamma(2.0, 0.5)), S2 + I --> 2I
            γ, I --> R
        end
        iv_h2 = ScheduledIntervention(2.0, [:γ => 0.5])
        p_h2 = SellkeProblem(rn_h2, [:S1 => 5, :S2 => 10, :I => 2, :R => 0], (0.0, 10.0),
                             [:β1 => 0.0, :β2 => 0.6, :γ => 0.2, :N => 17.0];
                             interventions = [iv_h2], seed = 1603)
        @test solve(p_h2, SellkeHybrid()).retcode == SciMLBase.ReturnCode.Success
        @test solve(p_h2, SellkeDiscrete(dt = 0.5)).retcode == SciMLBase.ReturnCode.Success

        # R16-H3: StatePulse add into driven compartment with [infectivity = Dirac(0.0)]
        rn_h3 = @sellke_network begin
            @species I(t) [infectivity = Dirac(0.0)]
            β, S + I --> 2I
            γ / (1 + I), I --> R
        end
        iv_h3 = ScheduledIntervention(1.0, Pair[]; state_pulses = [StatePulse(:add, nothing, :I, 1, false)])
        p_h3 = SellkeProblem(rn_h3, [:S => 2, :I => 0, :R => 0], (0.0, 2.0),
                             [:β => 100.0, :γ => 1e-6]; interventions = [iv_h3], seed = 1)
        @test solve(p_h3, SellkeHybrid())[:S][end] == 2
        @test solve(p_h3, SellkeDiscrete(dt = 1.0))[:S][end] == 2
    end

    @testset "R16-H4 & R16-M1 & R16-L13: Chain-binomial nonzero t0, :general_rtc, negative seed, JumpProcesses kwargs" begin
        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        p_sh = SellkeProblem(sir, [:S => 1, :I => 1, :R => 0], (738000.0, 738000.1), [:β => 1.0, :γ => 1.0])
        dp_sh = DiscreteProblem(p_sh; dt = 0.1, hazard_mode = :probability)
        sol_cb = solve(dp_sh, SellkeChainBinomial(); seed = -42)
        @test sol_cb.u[end] == [0, 1, 1]

        # R16-M1: :general_rtc with counter-like extra species & entry rate > 1
        rn_c = @reaction_network begin
            p_inf, S + I --> 2I + C
            p_rec, I --> R + C
            ξ, I --> I + W
        end
        p_c = SellkeProblem(rn_c, [:S => 5, :I => 5, :R => 0, :C => 0, :W => 0], (0.0, 2.0),
                            [:p_inf => 0.1, :p_rec => 0.2, :ξ => 5.0]; seed = 1)
        dp_c = DiscreteProblem(p_c; dt = 1.0, hazard_mode = :probability)
        @test solve(dp_c, SellkeChainBinomial()).retcode == SciMLBase.ReturnCode.Success

        # R16-L13: Sellke-only kwargs filtered in JumpProcesses solve + negative seed
        p_jp = SellkeProblem(sir, [:S => 10, :I => 2, :R => 0], (0.0, 5.0),
                             [:β => 0.05, :γ => 0.2]; save_events = false)
        sol_jp = solve(p_jp, SortingDirect(); seed = -7)
        @test sol_jp.retcode == SciMLBase.ReturnCode.Success
        # R21-H7: explicit maxevents is rejected rather than silently ignored
        p_jp_me = SellkeProblem(sir, [:S => 10, :I => 2, :R => 0], (0.0, 5.0),
                                [:β => 0.05, :γ => 0.2]; maxevents = 1000)
        @test_throws ArgumentError solve(p_jp_me, SortingDirect(); seed = -7)
    end

    @testset "R16-H5 & R16-H12 & R16-M4: Retrospective change-and-reset, driven [infectivity] dispatch, pruned founders" begin
        # R16-H5: Temporary change-and-reset non-carry dwell rejected
        rn_cr = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(τ), I --> R
        end
        ivs_cr = [
            ScheduledIntervention(1.0, [:β => 1000.0, :τ => 20.0]; carry_autonomous = false),
            ScheduledIntervention(2.0, [:β => 0.0, :τ => 5.0]; carry_autonomous = false),
        ]
        p_cr = SellkeProblem(rn_cr, [:S => 1, :I => 1, :R => 0], (0.0, 8.0),
                             [:β => 0.0, :τ => 5.0]; interventions = ivs_cr, seed = 1)
        s_cr = solve(p_cr, SellkeHybrid(); save_events = true)
        @test_throws ArgumentError retrospective_counterfactual(p_cr, s_cr, 3.0, nothing, s -> Float64(s[:R][end]); n_replicates = 2)

        # R16-H12: driven [infectivity] auto-dispatch does not crash in deterministic_sellke / coupled_fd_gradient
        rn_di = @sellke_network begin
            @species I(t) [infectivity = Gamma(2.0, 0.5)]
            β / N, S + I --> 2I
            γ / (1 + I), I --> R
        end
        p_di = SellkeProblem(rn_di, [:S => 10, :I => 2, :R => 0], (0.0, 5.0),
                             [:β => 0.4, :γ => 0.5, :N => 12.0]; seed = 1)
        @test deterministic_sellke(p_di).retcode == SciMLBase.ReturnCode.Success
        @test isfinite(coupled_fd_gradient(p_di, :β, s -> Float64(s[:R][end]); n_replicates = 8).gradient)

        # R16-M4: OrderStat / FinalSize / beta_interval / Individual / Hybrid / Discrete founder & class parity after pruning
        rn_pr = @reaction_network begin
            σ * β / N, V + I --> E + I
            β / N, S + I --> E + I
            α, E --> I
            γ, I --> R
        end
        p_pr = SellkeProblem(rn_pr, [:V => 5, :S => 20, :E => 2, :I => 3, :R => 0], (0.0, 50.0),
                             [:σ => 0.0, :β => 0.8, :α => 0.5, :γ => 0.3, :N => 30.0]; seed = 1604)
        fs_pr = final_size(p_pr)
        sol_os = solve(p_pr, SellkeOrderStat())
        sol_in = solve(p_pr, SellkeIndividual())
        @test (20 - sol_os[:S][end]) == fs_pr.total_infected
        @test (20 - sol_in[:S][end]) == fs_pr.total_infected
        bi = beta_interval(rn_pr, [:V => 5, :S => 20, :E => 2, :I => 3, :R => 0],
                           [:σ => 0.0, :β => 0.8, :α => 0.5, :γ => 0.3, :N => 30.0],
                           fs_pr.total_infected, p_pr.noise)
        @test bi.nonempty && bi.lo <= 0.8 <= bi.hi
    end

    @testset "R16-H6, H9, H10, H11, M2, M13, M14, M15, L5, L6, L7: Distributions & competing/residual/carry" begin
        # R16-H6: LocationScale _prob_at_inf & rare_event rejection
        latent_ls = LocationScale(1.0, 1.0, DiscreteNonParametric([1.0, Inf], [0.5, 0.5]))
        @test Sellke._prob_at_inf(latent_ls) == 0.5
        rn_seir = @reaction_network begin
            β, S + I --> E + I
            σ, E --> I
            γ, I --> R
        end
        rn_ls = with_sellke(rn_seir; exits = [(:E => :I) => latent_ls, (:I => :R) => Dirac(1.0)])
        p_ls = SellkeProblem(rn_ls, [:S => 1, :E => 1, :I => 0, :R => 0], (0.0, Inf), [:β => 1.0, :σ => 0.5, :γ => 1.0])
        @test_throws ArgumentError rare_event_final_size(p_ls, 1)

        # R16-H9: Censored discrete upper atom P(X = hi)
        sr_c = surrogate_rates_competing(UnivariateDistribution[censored(Binomial(2, 0.5), upper = 1), Exponential()])
        @test isapprox(sr_c.probs[1], 0.25 + 0.75 * exp(-1.0); atol = 1e-6)

        # R16-H10: Fractional discrete supports (MixtureModel of Diracs & Truncated DiscreteNonParametric)
        d_mix = MixtureModel([Dirac(0.5), Dirac(1.5)])
        sr_m = surrogate_rates_competing(UnivariateDistribution[d_mix, Exponential()])
        @test isapprox(sr_m.probs[1], 0.5 * (exp(-0.5) + exp(-1.5)); atol = 1e-6)
        r_m = sample_conditional_residual(SellkeNoise(1), d_mix, 0.8, Sellke.LANE_INIT, UInt64(1), 1, 1)
        @test isapprox(r_m, 0.7; atol = 1e-12)

        d_tdnp = truncated(DiscreteNonParametric([0.5, 1.5, 2.5], [0.2, 0.5, 0.3]), 0.0, 2.0)
        @test Sellke._safe_ccdf(d_tdnp, 1.6) == 0.0
        r_tdnp = sample_conditional_residual(SellkeNoise(1), d_tdnp, 0.7, Sellke.LANE_INIT, UInt64(1), 1, 1)
        @test isapprox(r_tdnp, 0.8; atol = 1e-12)

        d_mix3 = MixtureModel([Dirac(0.0), Dirac(0.5), Dirac(1.0)])
        @test isapprox(dwell_laplace(d_mix3, 1.0), (1.0 + exp(-0.5) + exp(-1.0)) / 3.0; atol = 1e-12)

        # R16-H11 & R16-L7: with_sellke counter declared in same call
        rn_cnt = @reaction_network begin
            β, S + I --> 2I
            γ, I --> D
        end
        rn_ok = with_sellke(rn_cnt; exits = [(:I => nothing) => Gamma(2.0, 1.0)],
                            species = Dict(:D => SpeciesSellkeSpec(is_counter = true)))
        @test has_sellke_metadata(rn_ok)
        @test_throws ArgumentError with_sellke(rn_cnt; exits = [(:I => :D) => Gamma(2.0, 1.0)],
                                               species = Dict(:D => SpeciesSellkeSpec(is_counter = true)))

        # R16-M13: carry_conditional_residual on censored continuous upper atom
        τ_cc = carry_conditional_residual(censored(Exponential(), upper = 1.0), Exponential(), 0.5, 1.0; u_carry = 0.5)
        @test isapprox(τ_cc, 1.0 + log(2.0); atol = 1e-10)

        # R16-M14: sample_conditional_residual at age 0 on lower-censored continuous
        r_lc = sample_conditional_residual(SellkeNoise(1), censored(Normal(-1.0, 1.0), lower = 0.0), 0.0,
                                           Sellke.LANE_INIT, UInt64(1), 1, 1)
        @test r_lc > 0.0

        # R16-M15: far-tail one-sided Truncated Exponential memorylessness
        r_te = sample_conditional_residual(SellkeNoise(1), truncated(Exponential(), lower = 800.0), 801.0,
                                           Sellke.LANE_INIT, UInt64(1), 1, 1)
        r_ex = sample_conditional_residual(SellkeNoise(1), Exponential(), 801.0,
                                           Sellke.LANE_INIT, UInt64(1), 1, 1)
        @test isapprox(r_te, r_ex; rtol = 1e-10)

        # R16-L5: Negative-scale LocationScale survival & conditional residual
        d_neg = 14.0 + (-4.0) * Beta(2.0, 5.0)
        @test isapprox(Sellke._safe_ccdf(d_neg, 2.0), 1.0; atol = 1e-12)
        r_neg = sample_conditional_residual(SellkeNoise(1), d_neg, 2.0, Sellke.LANE_INIT, UInt64(1), 1, 1)
        @test 8.0 <= r_neg <= 12.0

        # R16-L6: Zero-weight branching mean, Exponential(Inf) & Exponential(1e-308)
        srb = surrogate_rates_branching([1.0, 0.0], UnivariateDistribution[Dirac(2.0), Dirac(Inf)])
        @test isapprox(srb.mean_sojourn, 2.0; atol = 1e-12) && srb.rates == [0.5, 0.0]
        src_inf = surrogate_rates_competing([Exponential(Inf), Exponential(Inf)])
        @test src_inf.probs == [1.0, 0.0] && isinf(src_inf.mean_min)
        src_tiny = surrogate_rates_competing([Exponential(1e-308), Exponential(1e-308)])
        @test isapprox(src_tiny.probs[1], 0.5; atol = 1e-12) && isapprox(src_tiny.mean_min, 5e-309; rtol = 1e-12)
    end

    @testset "R16-H7, M6, M7, L10, L15: Diagnostics, likelihoods, censored ties, zero-age InitialHistory, KM left limit" begin
        # R16-H7: Explicit InitialHistory(:I => [0.0]) zero-age conditioning
        rn_ih = @sellke_network begin
            β, S + I --> 2I
            ~ Binomial(1, 0.5), I --> R
        end
        p_ih = SellkeProblem(rn_ih, [:S => 0, :I => 1, :R => 0], (0.0, 2.0), [:β => 0.1];
                             initial_condition = InitialHistory(:I => [0.0]), seed = 1)
        s_ih = solve(p_ih, SellkeIndividual(); save_events = true)
        @test isapprox(loglikelihood_sellke_path(s_ih), 0.0; atol = 1e-12)

        p_ih_c = remake(p_ih; tspan = (0.0, 0.5))
        s_ih_c = solve(p_ih_c, SellkeIndividual(); save_events = true)
        @test isapprox(loglikelihood_sellke_path(s_ih_c), 0.0; atol = 1e-12)

        # R16-M7: Censored continuous first-index tie in loglikelihood_sellke_path
        rn_tie = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(1.0), I --> R
            ~ censored(Exponential(), upper = 1.0), I --> D
        end
        p_tie = SellkeProblem(rn_tie, [:S => 0, :I => 10, :R => 0, :D => 0], (0.0, 2.0), [:β => 0.1]; seed = 1)
        s_tie = solve(p_tie, SellkeIndividual(); save_events = true)
        @test isfinite(loglikelihood_sellke_path(s_tie))

        # R16-M6: Total extinction 0/0 propensity in likelihood & split-coupled / auxiliary-path gradients
        rn_ext = @reaction_network begin
            β / (S + I), S + I --> 2I
            γ, I --> D
        end
        p_ext = SellkeProblem(rn_ext, [:S => 1, :I => 1, :D => 0], (0.0, 20.0), [:β => 0.5, :γ => 2.0]; seed = 1)
        s_ext = solve(p_ext, SellkeIndividual(); save_events = true)
        @test isfinite(loglikelihood_jump_path(s_ext))
        @test isfinite(loglikelihood_sellke_path(s_ext))
        @test isfinite(coupled_fd_gradient(p_ext, :β, u -> Float64(u[3]); coupling = :split, n_replicates = 10).gradient)
        @test isfinite(auxiliary_path_gradient(p_ext, :β, u -> Float64(u[3]); n_replicates = 10).gradient)

        # R16-L10: _logsumexp_weighted derivative at Dual(0.0, 1.0)
        ws_d = [_R16Dual(0.0, 1.0), _R16Dual(1.0, -1.0)]
        lcs_d = [_R16Dual(-0.5, 0.0), _R16Dual(-1.0, 0.0)]
        res_d = Sellke._logsumexp_weighted(ws_d, lcs_d, _R16Dual)
        @test isapprox(res_d.v, -1.0; atol = 1e-12)
        @test isapprox(res_d.d, exp(0.5) - 1.0; atol = 1e-12)

        # R16-L15: _kaplan_meier_exp1_calibration includes left-hand limit at observed event time
        _, _, km_err = Sellke._kaplan_meier_exp1_calibration([3.0], BitVector([false]))
        @test isapprox(km_err, 1.0 - exp(-3.0); atol = 1e-12)
    end

    @testset "R16-M11, M12, M16, L12: Laplace Duals, Truncated Exponential, DegreePGF, LeakyVaccine(Inf)" begin
        # R16-M11: InverseGaussianFrailty with ForwardDiff-like lexicographical Dual(0, 1)
        ig = InverseGaussianFrailty(0.5)
        h0 = _R16Dual(0.0, 1.0)
        @test isapprox(survival_laplace(ig, h0).d, -1.0; atol = 1e-12)
        @test isapprox(survival_laplace_deriv(ig, h0).d, 1.5; atol = 1e-12)
        @test isfinite(effective_hazard(ig, h0).d)
        @test isfinite(remaining_susceptibility_var(ig, h0).d)

        # R16-M12: LeakyVaccine, AllOrNothingVaccine, MultiHitThreshold Dual propagation
        for m in (LeakyVaccine(0.5, 0.5), AllOrNothingVaccine(0.5, 0.5), MultiHitThreshold(Weibull(2.0, 1.0)))
            @test isfinite(effective_hazard(m, h0).d)
            @test isfinite(remaining_susceptibility_var(m, h0).d)
        end

        # R16-M16: Truncated Exponential negative s Laplace & Euler-Lotka
        d_te0 = truncated(Exponential(), lower = 0.0)
        @test isapprox(dwell_laplace(d_te0, -0.9), 10.0; rtol = 1e-12)
        @test isapprox(euler_lotka_r(d_te0, 0.1), -0.9; rtol = 1e-10)

        # R16-L12: DegreePGF tilted moments & LeakyVaccine(0.5, 1.0) at Inf
        dpgf = DegreePGF(Poisson(1000))
        @test isapprox(remaining_susceptibility_var(dpgf, 0.6), 1000.0 * exp(-0.6); rtol = 1e-12)
        @test isapprox(effective_hazard(dpgf, 2.0), 1000.0 * exp(-2.0); rtol = 1e-12)
        @test isapprox(survival_laplace(LeakyVaccine(0.5, 1.0), Inf), 0.5; atol = 1e-12)
    end

    @testset "R16-M8, M9, M18, H8, M19, L8, L9, L11, L13: Oracles, Inference, Observations, Rare Events, DSL" begin
        # R16-M8: Clearing embedded @interventions allows final_size and SellkeRTC
        rn_iv = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
            @interventions begin
                scale_param(:β, 0.5; during = TimeSpan(5.0, 10.0), id = :lock)
            end
        end
        p_iv_cl = remake(SellkeProblem(rn_iv, [:S => 10, :I => 2, :R => 0], (0.0, 20.0),
                                       [:β => 0.4, :γ => 0.2, :N => 12.0]); interventions = nothing)
        @test final_size(p_iv_cl).total_infected >= 0
        @test solve(p_iv_cl, SellkeRTC()).retcode == SciMLBase.ReturnCode.Success

        # R16-M9: beta_interval terminates cleanly on non-infectious closed cycle R1 <--> R2
        rn_cyc = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R1
            a, R1 --> R2
            b, R2 --> R1
        end
        bi_cyc = beta_interval(rn_cyc, [:S => 1, :I => 1, :R1 => 0, :R2 => 0],
                               [:β => 1.0, :γ => 1.0, :a => 1.0, :b => 1.0], 0, SellkeNoise(1))
        @test bi_cyc.nonempty && bi_cyc.lo == 0.0 && bi_cyc.hi > 0.0

        # R16-M18: ball_final_size_exact on Dirac(Inf), Exponential(Inf), truncated(Exponential(), lower=0)
        @test ball_final_size_exact(2, 1, 1.0, 3, Dirac(Inf)) == [0.0, 0.0, 1.0]
        @test ball_final_size_exact(1, 1, 1.0, 2, Exponential(Inf)) == [0.0, 1.0]
        a_bf = ball_final_size_exact(40, 1, 1.0, 41, Exponential())
        b_bf = ball_final_size_exact(40, 1, 1.0, 41, truncated(Exponential(), lower = 0.0))
        @test maximum(abs.(a_bf .- b_bf)) < 1e-14

        # R16-H8 & R16-M19: Censored prior rejected in _make_bijection; SIRS with base ω=0 rejected in centered/ASIS
        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        p_sir = SellkeProblem(sir, [:S => 1, :I => 1, :R => 0], (0.0, 1.0), [:β => 0.5, :γ => 1.0])
        @test_throws ArgumentError ncp_elliptical_slice(p_sir, [:β => censored(Normal(), lower = 0.0)], s -> 0.0; n_samples = 10, burnin = 2)

        sirs = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        p_sirs0 = SellkeProblem(sirs, [:S => 5, :I => 2, :R => 0], (0.0, 5.0),
                                [:β => 0.5, :γ => 0.2, :ω => 0.0, :N => 7.0])
        @test_throws ArgumentError centered_da_mcmc(p_sirs0, [:ω => Uniform(0.0, 0.2)], s -> 0.0; n_samples = 10, burnin = 2)

        # R16-L11: Extreme Binomial & NegativeBinomial log-PMF
        @test isapprox(observation_loglikelihood(BinomialReporting(1e-15), [10^15], [1]), -1.0; atol = 1e-6)
        ll_nb_ext = observation_loglikelihood(NegativeBinomialReporting(1.0, 1e308), [1e308], [1])
        @test isfinite(ll_nb_ext) && ll_nb_ext < 0.0

        # R16-L8: Inert compartment V0 > 0 preserves exact β / (N - V0) in continuum_sellke / rare_event
        rn_inert = @reaction_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        # Add inert compartment V
        rn_v = @reaction_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
            0.0, V --> V
        end
        p_v = SellkeProblem(rn_v, [:S => 90, :I => 10, :R => 0, :V => 50], (0.0, 20.0), [:β => 0.4, :γ => 0.2])
        cs_v = continuum_sellke(p_v)
        @test isapprox(cs_v.β_eff / 150.0, 0.4 / 100.0; rtol = 1e-10)

        # R16-L13: Chained comparison in DSL closure
        rn_cmp = @sellke_network begin
            @parameters β τ N
            β / N, S + I --> 2I
            ~ (2.0 < τ < 10.0 ? Gamma(2.0, τ / 2.0) : Exponential(1.0)), I --> R
        end
        p_cmp = SellkeProblem(rn_cmp, [:S => 10, :I => 2, :R => 0], (0.0, 10.0), [:β => 0.4, :τ => 4.0, :N => 12.0])
        @test solve(p_cmp, SellkeIndividual()).retcode == SciMLBase.ReturnCode.Success
    end
end
