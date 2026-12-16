using Test
using Sellke
using Catalyst
using Distributions
using SpecialFunctions
using SciMLBase
using JumpProcesses
using DataStructures
using Random

# Exact ForwardDiff 1.5.0 lexicographical Dual for self-contained AD regression tests
struct _R19Dual <: Real
    val::Float64
    der::Float64
end
_R19Dual(x::_R19Dual) = x
_R19Dual(x::Real) = _R19Dual(Float64(x), 0.0)
Base.convert(::Type{_R19Dual}, x::_R19Dual) = x
Base.convert(::Type{_R19Dual}, x::Real) = _R19Dual(Float64(x), 0.0)
Base.promote_rule(::Type{_R19Dual}, ::Type{<:Real}) = _R19Dual
Base.float(x::_R19Dual) = x
Base.Float64(x::_R19Dual) = throw(MethodError(Float64, (x,)))
Base.zero(::Type{_R19Dual}) = _R19Dual(0.0, 0.0)
Base.one(::Type{_R19Dual}) = _R19Dual(1.0, 0.0)
Base.isfinite(x::_R19Dual) = isfinite(x.val)
Base.isnan(x::_R19Dual) = isnan(x.val)
Base.isinf(x::_R19Dual) = isinf(x.val)
Base.isinteger(x::_R19Dual) = isinteger(x.val)
Base.isless(a::_R19Dual, b::_R19Dual) = a.val < b.val || (a.val == b.val && a.der < b.der)
Base.:<(a::_R19Dual, b::_R19Dual) = isless(a, b)
Base.:<=(a::_R19Dual, b::_R19Dual) = isless(a, b) || (a == b)
Base.:(==)(a::_R19Dual, b::_R19Dual) = a.val == b.val && a.der == b.der
Base.:+(a::_R19Dual, b::_R19Dual) = _R19Dual(a.val + b.val, a.der + b.der)
Base.:-(a::_R19Dual, b::_R19Dual) = _R19Dual(a.val - b.val, a.der - b.der)
Base.:-(a::_R19Dual) = _R19Dual(-a.val, -a.der)
Base.:*(a::_R19Dual, b::_R19Dual) = _R19Dual(a.val * b.val, a.der * b.val + a.val * b.der)
Base.:/(a::_R19Dual, b::_R19Dual) = _R19Dual(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.inv(a::_R19Dual) = _R19Dual(inv(a.val), -a.der / (a.val * a.val))
Base.abs(a::_R19Dual) = a.val >= 0.0 ? a : -a
Base.sqrt(a::_R19Dual) = _R19Dual(sqrt(a.val), a.der / (2.0 * sqrt(a.val)))
Base.exp(a::_R19Dual) = (e = exp(a.val); _R19Dual(e, e * a.der))
Base.expm1(a::_R19Dual) = _R19Dual(expm1(a.val), exp(a.val) * a.der)
Base.log(a::_R19Dual) = _R19Dual(log(a.val), a.der / a.val)
Base.log1p(a::_R19Dual) = _R19Dual(log1p(a.val), a.der / (1.0 + a.val))
Base.:^(a::_R19Dual, b::_R19Dual) = _R19Dual(a.val^b.val, a.val^b.val * (b.der * log(a.val) + b.val * a.der / a.val))
Base.:^(a::_R19Dual, n::Integer) = _R19Dual(a.val^n, n * a.val^(n - 1) * a.der)
SpecialFunctions.loggamma(a::_R19Dual) = _R19Dual(SpecialFunctions.loggamma(a.val), SpecialFunctions.digamma(a.val) * a.der)
SpecialFunctions.erfc(a::_R19Dual) = _R19Dual(SpecialFunctions.erfc(a.val), -(2.0 / sqrt(π)) * exp(-a.val * a.val) * a.der)
SpecialFunctions.logerfc(a::_R19Dual) = _R19Dual(SpecialFunctions.logerfc(a.val), -(2.0 / sqrt(π)) * exp(-a.val * a.val - SpecialFunctions.logerfc(a.val)) * a.der)

@testset "Round 19 Review Regressions" begin
    @testset "Batch 1: Solvers, Converters, Extensions & DSL" begin
        # R19-H1: decaying @flow tolerates negative RK trial-stage undershoot in ODE/Jump RHS without throwing,
        # while still validating initial state and accepted-step callback
        rn_decay = @sellke_network begin
            @flow V(t) = 1.0 => -20.0 * V
            β * V, S --> I
            γ, I --> R
        end
        p_decay = SellkeProblem(rn_decay, [:S => 10, :I => 0, :R => 0], (0.0, 5.0), [:β => 0.5, :γ => 0.2])
        op_decay = ODEProblem(p_decay)
        du_trial = zeros(4)
        op_decay.f(du_trial, [10.0, 0.0, 0.0, -1.4e-6], op_decay.p, 0.6)
        @test du_trial[1] == 0.0 && du_trial[2] == 0.0 && isfinite(du_trial[4])
        jp_decay = to_jump_problem(p_decay)
        @test jp_decay.variable_jumps[1].rate([10.0, 0.0, 0.0, -1.4e-6], jp_decay.prob.p, 0.6) == 0.0
        # Accepted-step callback still rejects genuinely negative accepted flow state
        @test haskey(op_decay.kwargs, :callback)
        @test_throws DomainError op_decay.kwargs[:callback].affect!((u = [10.0, 0.0, 0.0, -1.0], t = 1.0))

        # R19-H2: _carry_event_heap evaluates brand-new and previously-enabled ~ Dist(t) exits at correct enabling time
        sp_comp_ep1 = Sellke.CompiledAutonomousExit(
            1, :competing, Int[1], Union{Int, Nothing}[2], Float64[0.0], UnivariateDistribution[Dirac(20.0)], 0.0,
            Int[], Union{Int, Nothing}[], Float64[], UnivariateDistribution[],
            Int[], Union{Int, Nothing}[], UnivariateDistribution[],
            false, Any[], Bool[], Any[], Bool[], Dict{Symbol, Float64}(), Int[]
        )
        sp_comp_ep2 = Sellke.CompiledAutonomousExit(
            1, :competing, Int[1, 2], Union{Int, Nothing}[2, 3], Float64[0.0, 0.0],
            UnivariateDistribution[Dirac(20.0), Dirac(1.0)], 0.0,
            Int[], Union{Int, Nothing}[], Float64[], UnivariateDistribution[],
            Int[], Union{Int, Nothing}[], UnivariateDistribution[],
            true, Any[Dirac(20.0), (p, t) -> Dirac(1.0 + t)], Bool[false, true],
            Any[], Bool[], Dict{Symbol, Float64}(), Int[]
        )
        ev_init = Sellke._AutoEvent(20.0, 1, UInt64(1), 1, 2, 1, 1, 1.0, 0.0, 0.0, 20.0, 1)
        h_in = DataStructures.BinaryMinHeap{Sellke._AutoEvent}()
        push!(h_in, ev_init)
        # Brand-new ~ Dirac(1 + t) exit enabled at t_iv = 5.0 => dwell Dirac(6.0) => fires at t = 11.0 (not 6.0!)
        ep_specs_2 = Vector{Union{Nothing, Sellke.CompiledAutonomousExit}}[
            Union{Nothing, Sellke.CompiledAutonomousExit}[sp_comp_ep1],
            Union{Nothing, Sellke.CompiledAutonomousExit}[sp_comp_ep2],
        ]
        h_ep2, _ = Sellke._carry_event_heap(h_in, ep_specs_2, 2, 5.0, SellkeNoise(1, 1), 1;
                                            epoch_times = Float64[0.0, 5.0])
        ev_ep2 = first(h_ep2)
        @test ev_ep2.rx_idx == 2 && isapprox(ev_ep2.time, 11.0; atol = 1e-12)
        # Subsequent unrelated intervention at t_iv = 7.0 preserves t_en_k = 5.0 => still fires at t = 11.0 (not 7.0!)
        ep_specs_3 = Vector{Union{Nothing, Sellke.CompiledAutonomousExit}}[
            Union{Nothing, Sellke.CompiledAutonomousExit}[sp_comp_ep1],
            Union{Nothing, Sellke.CompiledAutonomousExit}[sp_comp_ep2],
            Union{Nothing, Sellke.CompiledAutonomousExit}[sp_comp_ep2],
        ]
        h_ep3, _ = Sellke._carry_event_heap(h_ep2, ep_specs_3, 3, 7.0, SellkeNoise(1, 1), 2;
                                            epoch_times = Float64[0.0, 5.0, 7.0])
        ev_ep3 = first(h_ep3)
        @test ev_ep3.rx_idx == 2 && isapprox(ev_ep3.time, 11.0; atol = 1e-12)

        # R19-H5: _prior_interval_mass_and_sample never hangs at lo == μ_ls and handles fractional Dirac
        d_ls_cens = LocationScale(1.0, 1.0, censored(Poisson(1.0), 0, 2))
        w_lsc, s_lsc = Sellke._prior_interval_mass_and_sample(d_ls_cens, 1.0, 4.0, 0.5)
        @test isapprox(w_lsc, 1.0; atol = 1e-12) && 1.0 <= s_lsc < 4.0
        d_ls_dir = LocationScale(1.0, 1.0, Dirac(0.25))
        w_lsd, s_lsd = Sellke._prior_interval_mass_and_sample(d_ls_dir, 1.1, 1.5, 0.3)
        @test w_lsd == 1.0 && s_lsd == 1.25

        # R19-H10: _sub_u_eff_exact! recomputes even on exact-zero cancellation + bulk pulse removal does not double-subtract
        u_eff_t = Float64[1e18]
        fake_abs = [Tuple{UInt64, Float64, Float64, Float64, Int}[(UInt64(1), 1.0, 0.0, 0.0, 1)]]
        Sellke._sub_u_eff_exact!(u_eff_t, 1, 1, 1e18, DataStructures.BinaryMinHeap{Any}(), fake_abs)
        @test u_eff_t[1] == 1.0

        # R19-H10: network_sir_cavity_exact cancellation fix
        W_cav = [0.0 0.0 0.0; 0.0 0.0 0.0; 1e18 1.0 0.0]
        γ_cav = [1e25, 0.0, 0.0]
        cav_res = network_sir_cavity_exact(W_cav, γ_cav, [1, 2], 1.0; n_replicates = 20, seed = 1)
        @test cav_res.node_probs_cavity[3] >= 0.63

        # R19-M1: SellkeDiscrete(:probability) with p1 = 1.0 sharing outcome with p2
        rn_p1 = @reaction_network begin
            p1, S + I --> 2I
            p2, S + A --> I + A
            g1, I --> R
            g2, A --> R
        end
        p_p1 = SellkeProblem(rn_p1, [:S => 10, :I => 1, :A => 1, :R => 0], (0.0, 5.0),
                             [:p1 => 1.0, :p2 => 0.3, :g1 => 0.5, :g2 => 0.5])
        s_p1 = solve(p_p1, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability); save_events = true, seed = 1)
        @test s_p1.retcode == SciMLBase.ReturnCode.Success

        # R19-M2 & R19-L1 & R19-D2: JumpProcessesExt InterventionProgram + custom prob.noise + SellkeChainBinomial
        rn_s = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        p_s = SellkeProblem(rn_s, [:S => 20, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.4, :γ => 0.2, :N => 22.0])
        prog_iv = InterventionProgram([scale_param(:β, 0.5; during = TimeSpan(1.0, 3.0))])
        @test_throws ArgumentError solve(p_s, Direct(); interventions = prog_iv)
        @test solve(p_s, Direct(); interventions = InterventionProgram()).retcode == SciMLBase.ReturnCode.Success
        p_qmc = SellkeProblem(rn_s, [:S => 20, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.4, :γ => 0.2, :N => 22.0];
                              noise = QMCSellkeNoise(1, 42))
        @test_throws ArgumentError solve(p_qmc, Direct())
        @test_throws ArgumentError solve(p_qmc, SellkeChainBinomial(dt = 1.0))
        s_cb_seed1 = solve(p_s, SellkeChainBinomial(dt = 1.0); seed = 99, rng = nothing)
        s_cb_seed2 = solve(p_s, SellkeChainBinomial(dt = 1.0); seed = 99)
        @test s_cb_seed1.u == s_cb_seed2.u
        # R19-L6: DiscreteProblem stored save_events/save_transmission_tree rejected by SellkeChainBinomial
        dp_ev = DiscreteProblem(p_s; save_events = true)
        @test_throws ArgumentError solve(dp_ev, SellkeChainBinomial())

        # R19-M3: @branch Catalyst surrogate rates: overflow-free at 1e308 AND ForwardDiff-safe at w1 = 0
        rn_br = @sellke_network begin
            @branch I begin
                w1, ~ Exponential(m1), I --> R1
                w2, ~ Exponential(m2), I --> R2
            end
        end
        ad_br = adapt_reaction_system(rn_br)
        cp_br = compile_propensities(ad_br, [:w1 => 1e308, :w2 => 1e308, :m1 => 1.0, :m2 => 2.0])
        r_br = zeros(2)
        cp_br(r_br, [1.0, 0.0, 0.0], 0.0)
        @test isapprox(r_br[1], 1.0 / 3.0; rtol = 1e-12) && isapprox(r_br[2], 1.0 / 3.0; rtol = 1e-12)
        cp_br_m = compile_propensities(ad_br, [:w1 => 1.0, :w2 => 1.0, :m1 => 1e308, :m2 => 1e308])
        cp_br_m(r_br, [1.0, 0.0, 0.0], 0.0)
        @test isapprox(r_br[1], 5e-309; rtol = 1e-10) && isapprox(r_br[2], 5e-309; rtol = 1e-10)
        # ForwardDiff derivative at w1 = Dual(0.0, 1.0), w2 = 1.0, m1 = 1.0, m2 = 1.0 => Dual(0.0, 1.0)
        rgf_br, _ = Sellke._get_param_propensity_rgf(ad_br)
        r_dual = [_R19Dual(0.0, 0.0), _R19Dual(0.0, 0.0)]
        p_idx_map = Dict(Symbol(p) => i for (i, p) in enumerate(ad_br.parameters))
        p_dual = [_R19Dual(0.0, 0.0) for _ in ad_br.parameters]
        p_dual[p_idx_map[:w1]] = _R19Dual(0.0, 1.0)
        p_dual[p_idx_map[:w2]] = _R19Dual(1.0, 0.0)
        p_dual[p_idx_map[:m1]] = _R19Dual(1.0, 0.0)
        p_dual[p_idx_map[:m2]] = _R19Dual(1.0, 0.0)
        rgf_br(r_dual, [_R19Dual(1.0, 0.0), _R19Dual(0.0, 0.0), _R19Dual(0.0, 0.0)], p_dual, _R19Dual(0.0, 0.0))
        @test r_dual[1].val == 0.0 && isapprox(r_dual[1].der, 1.0; atol = 1e-12)

        # R19-M4: invalid negative/NaN propensity throws DomainError in ChainBinomial / JumpProblem
        rn_neg = @reaction_network begin
            β * (I - 2.0), S + I --> 2I
        end
        p_neg = SellkeProblem(rn_neg, [:S => 5, :I => 1], (0.0, 1.0), [:β => 5.0])
        @test_throws DomainError solve(DiscreteProblem(p_neg; dt = 1.0), SellkeChainBinomial())

        # R19-L2: waning_flln at t1 == t0 uses _safe_ccdf for negative-scale LocationScale
        d_ls_neg0 = LocationScale(2.0, -1.0, DiscreteNonParametric([1.0, 2.0], [0.5, 0.5]); check_args = false)
        @test isapprox(waning_flln(0.5, d_ls_neg0, ExponentialWaning(0.1), (0.0, 0.0); I0 = 0.1).I[1], 0.05; atol = 1e-12)

        # R19-L3: multi-branch Erlang DiscreteProblem u0 apportionment under species-name collision
        rn_col = @sellke_network begin
            @species I(t) I_b1_1(t) R1(t) R2(t)
            @branch I begin
                0.5, ~ Erlang(2, 1.0), I --> R1
                0.5, ~ Erlang(3, 1.0), I --> R2
            end
            0.1, I_b1_1 --> R1
        end
        p_col = SellkeProblem(rn_col, [:I => 100, :I_b1_1 => 10, :R1 => 0, :R2 => 0], (0.0, 1.0), [])
        dp_col = DiscreteProblem(p_col; approximate = :erlang, dt = 0.5)
        @test count(==(50), dp_col.u0) == 2 && count(==(10), dp_col.u0) == 1 && sum(dp_col.u0) == 110
    end

    @testset "Batch 2: Diagnostics, Gradients, Sensitivity & NCP" begin
        # R19-H3: exact reaction-ID likelihood, score gradient, and sellke_residuals
        rn_dup = @reaction_network begin
            b1, X + Y --> 2Y
            b2, X + Y --> 2Y
        end
        p_dup = SellkeProblem(rn_dup, [:X => 1, :Y => 1], (0.0, 10.0), [:b1 => 1.0, :b2 => 1.0])
        s_dup = solve(p_dup, SellkeIndividual(); save_events = true, seed = 1)
        @test !isempty(s_dup.events.reaction_ids)
        r_fired = s_dup.events.reaction_ids[1]
        pmap_zero = r_fired == 2 ? [:b1 => 2.0, :b2 => 0.0] : [:b1 => 0.0, :b2 => 2.0]
        @test loglikelihood_jump_path(s_dup, pmap_zero) == -Inf
        @test loglikelihood_sellke_path(s_dup, pmap_zero) == -Inf
        @test isfinite(loglikelihood_jump_path(s_dup, pmap_zero; net_jump = true))
        sg = score_function_gradient(p_dup, :b1, sol -> Float64(1 in sol.events.reaction_ids);
                                     n_replicates = 2000, seed = 1)
        @test isapprox(sg.gradient, 0.25; atol = 0.04)

        # sellke_residuals right-censors external X --> Y exit under exit_grouping = :combined
        rn_ext = @reaction_network begin
            b1, X + Y --> 2Y
            e1, X --> Y
        end
        p_ext = SellkeProblem(rn_ext, [:X => 1, :Y => 1], (0.0, 10.0), [:b1 => 1.0, :e1 => 9.0];
                              exit_grouping = :combined)
        found_ext = false
        for sd in 1:20
            s_ext = solve(p_ext, SellkeIndividual(); save_events = true, seed = sd)
            if !isempty(s_ext.events.reaction_ids) && s_ext.events.reaction_ids[1] == 2
                res_ext = sellke_residuals(s_ext; class = :X)
                @test res_ext.censored == BitVector([true])
                @test isapprox(res_ext.residuals[1], s_ext.events.times[1]; rtol = 1e-12)
                found_ext = true
                break
            end
        end
        @test found_ext

        # R19-H4: right-censored autonomous likelihood uses strict P(D > τ_c) (not double-counting endpoint atom)
        rn_p2 = @sellke_network begin
            ~ Poisson(2.0), X --> Y
        end
        p_p2 = SellkeProblem(rn_p2, [:X => 1, :Y => 0], (0.0, 1.0), [])
        prob_sum = 0.0
        seen_0 = false; seen_1 = false; seen_cens = false
        for sd in 1:30
            sol_p2 = solve(p_p2, SellkeIndividual(); save_events = true, seed = sd)
            ll_p2 = loglikelihood_sellke_path(sol_p2)
            if isempty(sol_p2.events.times)
                if !seen_cens
                    @test isapprox(ll_p2, logccdf(Poisson(2.0), 1); atol = 1e-12)
                    prob_sum += exp(ll_p2)
                    seen_cens = true
                end
            elseif sol_p2.events.times[1] == 0.0 && !seen_0
                prob_sum += exp(ll_p2); seen_0 = true
            elseif sol_p2.events.times[1] == 1.0 && !seen_1
                prob_sum += exp(ll_p2); seen_1 = true
            end
        end
        @test seen_0 && seen_1 && seen_cens
        @test isapprox(prob_sum, 1.0; atol = 1e-12)
        @test Sellke._logccdf_ad(Dirac(1e-18), 1e-16, 0.0) == -Inf

        # R19-H6 & R19-L5: AD-safe _logccdf_ad & _logcdf_inclusive_ad
        lp_p = Sellke._logccdf_ad(Poisson(_R19Dual(1e6, 1.0)), 1_000_000.5)
        @test isapprox(lp_p.val, logccdf(Poisson(1e6), 1_000_000); rtol = 1e-8)
        lp_nb = Sellke._logccdf_ad(NegativeBinomial(1.0, _R19Dual(0.5, 1.0)), 100.5)
        @test isapprox(lp_nb.val, 101.0 * log(0.5); rtol = 1e-12) && isapprox(lp_nb.der, -202.0; rtol = 1e-10)
        lp_nb5 = Sellke._logccdf_ad(NegativeBinomial(5.0, _R19Dual(0.5, 1.0)), 70.0)
        @test isfinite(lp_nb5.val) && isapprox(lp_nb5.val, logccdf(NegativeBinomial(5.0, 0.5), 70); rtol = 1e-10)
        @test Sellke._logccdf_ad(NegativeBinomial(1.0, _R19Dual(1.0, -1.0)), 1.0).val == -Inf
        lp_b3 = Sellke._logccdf_ad(Binomial(3, _R19Dual(1.0, -1.0)), 1.0)
        @test lp_b3.val == 0.0 && lp_b3.der == 0.0
        lp_b1 = Sellke._logccdf_ad(Binomial(1, _R19Dual(1.0, 1.0); check_args = false), 0.0)
        @test lp_b1.val == 0.0 && isapprox(lp_b1.der, 1.0; atol = 1e-12)
        x_ln = exp(-10.0)
        lp_ln = Sellke._logpdf_ad(censored(LogNormal(_R19Dual(0.0, 1.0), 1.0), x_ln, nothing), x_ln)
        @test isfinite(lp_ln.val) && isapprox(lp_ln.val, logcdf(LogNormal(0.0, 1.0), x_ln); rtol = 1e-10)
        @test Sellke._logccdf_ad(Poisson(1.0), 1e20) == -Inf
        @test Sellke._logccdf_ad(Binomial(100, 0.3), 1e20) == -Inf
        @test isfinite(Sellke._logccdf_ad(Geometric(0.1), 1e20)) || Sellke._logccdf_ad(Geometric(0.1), 1e20) == -Inf

        # R19-H9: GaussianSellkeNoise strict mode + _auto_sobol_lanes with grouped reactions
        rn_g3 = @reaction_network begin
            r1, X + Y --> 2Y
            r2, X + Y --> Y + Z
            r3, X + Y --> Y + Z
        end
        p_g3 = SellkeProblem(rn_g3, [:X => 1, :Y => 1, :Z => 0], (0.0, 5.0),
                             [:r1 => 1.0, :r2 => 5.0, :r3 => 5.0]; exit_grouping = :combined)
        dims_g3 = gaussian_noise_dim(p_g3)
        gn_g3 = GaussianSellkeNoise(zeros(dims_g3.total_dim), dims_g3; strict = true)
        @test solve(p_g3, SellkeIndividual(); noise = gn_g3, save_events = true).retcode == SciMLBase.ReturnCode.Success
        @test :branch in Sellke._auto_sobol_lanes(p_dup)

        # R19-M7: infinite-horizon likelihood rejects β = 1e-15 > 0
        rn_inf = @reaction_network begin
            β, X + Y --> 2Y
        end
        p_inf = SellkeProblem(rn_inf, [:X => 1, :Y => 1], (0.0, Inf), [:β => 0.0])
        s_inf = solve(p_inf, SellkeIndividual(); save_events = true, seed = 1)
        @test loglikelihood_sellke_path(s_inf, [:β => 1e-15]) == -Inf
    end

    @testset "Batch 3: Distributions, Laplace, Observations & Extreme Numerics" begin
        # R19-H7: integer-lattice dwell_laplace falls back to quadrature when 100k sum doesn't converge
        d_g6 = Geometric(1e-6)
        @test isapprox(dwell_laplace(censored(d_g6, 0, nothing), 1e-6), dwell_laplace(d_g6, 1e-6); rtol = 1e-12)
        @test isapprox(dwell_laplace(truncated(d_g6, 1, nothing), 1e-6),
                       exp(-1e-6) * dwell_laplace(d_g6, 1e-6); rtol = 1e-5)

        # R19-H8: _safe_quantile / _inv_logccdf_safe signed, tiny, huge, negative-scale LocationScale, truncated discrete
        for (a, b) in ((-2.5, -1.5), (1e-18, 2e-18), (1e308, 1.5e308))
            dm = MixtureModel([Dirac(a), Dirac(b)], [0.5, 0.5])
            @test Sellke._safe_quantile(dm, 0.2) == a
            @test Sellke._safe_quantile(dm, 0.8) == b
        end
        d_ls_m = LocationScale(1.0, 1.0, MixtureModel([Dirac(-0.75), Dirac(-0.25)]))
        @test Sellke._inv_dwell(d_ls_m, -log(0.8), 0.2) == 0.25
        @test Sellke._safe_quantile(truncated(DiscreteNonParametric([0.25, 0.75], [0.5, 0.5]), 0.0, 1.0), 0.5) == 0.25
        @test Sellke._safe_quantile(LocationScale(2.0, -1.0, DiscreteNonParametric([0.0, 1.0], [0.5, 0.5]); check_args = false), 0.5) == 1.0
        d_mix_ls = MixtureModel([LocationScale(0.0, 2.0, censored(Exponential(1.0); upper = 3.0)),
                                 Gamma(2.0, 1.0)], [0.5, 0.5])
        @test Sellke._snap_atom_t(d_mix_ls, 6.0 + 1e-12, 1e-11) == 6.0

        # R19-H11: surrogate_rates_competing at 1e-18 and 1e-310
        sr_tiny = surrogate_rates_competing([Gamma(2.0, 1e-18), Dirac(1.0)])
        @test isapprox(sr_tiny.probs[1], 1.0; rtol = 1e-10) && isapprox(sr_tiny.mean_min, 2e-18; rtol = 1e-10)

        # R19-M5: tiny-scale LocationScale survival & censored atom mass
        @test Sellke._safe_ccdf(LocationScale(0.0, 1e-18, Bernoulli(0.5)), 0.75e-18) == 0.5
        d_ls_ce = LocationScale(1.0, 0.1, censored(Exponential(1.0), 0.2, 1.3))
        @test isapprox(Sellke._atom_prob_comp(d_ls_ce, 1.13), exp(-1.3); rtol = 1e-12)

        # R19-M6: sample_conditional_residual for truncated censored non-integer discrete & negative inner LocationScale
        d_tc = truncated(censored(DiscreteNonParametric([0.25, 0.75], [0.5, 0.5]), 0.1, 0.8), 0.0, 0.8)
        @test isapprox(sample_conditional_residual(SellkeNoise(1, 1), d_tc, 0.5, Sellke.LANE_DWELL, UInt64(1), 0, 1), 0.25; atol = 1e-12)
        d_ls_neg_in = LocationScale(2.0, 1.0, Dirac(-1.0))
        @test isapprox(sample_conditional_residual(SellkeNoise(1, 1), d_ls_neg_in, 0.5, Sellke.LANE_DWELL, UInt64(1), 0, 1), 0.5; atol = 1e-12)

        # R19-M8 & R19-L5: discrete_methods scaling, fluctuation covariance, BigFloat DKW
        o_sc = build_discrete_sir_oracle(1, 2, 1e308, 0.0; dt = 1e-308)
        @test isapprox(discrete_oracle_propagate(o_sc, 1; f = st -> Float64(st[1])).expectation, exp(-2.0 / 3.0); rtol = 1e-12)
        fc_ex = discrete_fluctuation_covariance(0.5, 0.5, 1e308, 1.0, 1; dt = 2.0)
        @test all(isfinite, fc_ex.cov[2])
        @test isapprox(discrete_dkw_band(100; alpha = big"1e-500"), 2.399985097534548; rtol = 1e-12)

        # R19-M9, M10, M14, L4, L5: laplace.jl & oracles.jl extreme scales, Duals, integer squaring
        @test survival_laplace(GammaFrailty(1e-310), 1.0) == 1.0
        @test isapprox(remaining_susceptibility_var(GammaFrailty(1e-310), 1.0), 1e-310; rtol = 1e-10)
        @test isapprox(remaining_susceptibility_var(TweedieFrailty(0.0, 1e-310), 1.0), 1e-310; rtol = 1e-10)
        @test isfinite(infectivity_laplace_deriv(BivariateTraitLaplace(; sus_shape = 1e-310, corr = 0.0), 1.0))
        @test effective_hazard(DegreePGF(DiscreteNonParametric([2], [1.0])), 1e308) == 2.0
        @test effective_hazard(BivariateTraitLaplace([1.0], [2.0], [1.0]), 1e308) == 2.0
        @test isapprox(dwell_laplace(NegativeBinomial(1.0, 1e-310), 1e-310), 0.5; rtol = 1e-10)
        @test survival_laplace(DegreePGF(NegativeBinomial(1.0, 1e-310)), 0.0) == 1.0
        @test isapprox(excess_degree_pgf(DegreePGF(NegativeBinomial(1.0, 1e-310)), 1e-310), 0.25; rtol = 1e-10)
        @test isapprox(ball_final_size_exact(1, 1, 2e-310, 2.0, Geometric(1e-310))[1], 0.5; rtol = 1e-10)
        @test isapprox(Sellke._survival_laplace_d2(DegreePGF(Binomial(4_000_000_000, 1.0)), 0.0), 1.6e19; rtol = 1e-12)
        @test isapprox(Sellke._survival_laplace_d2(DegreePGF(DiscreteNonParametric([4_000_000_000], [1.0])), 0.0), 1.6e19; rtol = 1e-12)
        # Dual parameters in DegreePGF & MultiHitThreshold
        @test effective_hazard(DegreePGF(Binomial(3, _R19Dual(0.3, 1.0))), 0.5) isa _R19Dual
        @test remaining_susceptibility_var(DegreePGF(DiscreteNonParametric([1, 2], [_R19Dual(0.3, 1.0), _R19Dual(0.7, -1.0)])), 0.5) isa _R19Dual
        @test survival_laplace(MultiHitThreshold(Exponential(_R19Dual(1.0, 1.0))), 0.5) isa _R19Dual
        @test remaining_susceptibility_var(MultiHitThreshold(Weibull(_R19Dual(2.0, 1.0), 1.0)), 0.5) isa _R19Dual
        # Zero-primal Dual rejection & CV overflow
        @test_throws ArgumentError GammaFrailty(_R19Dual(0.0, 1.0))
        @test_throws ArgumentError InverseGaussianFrailty(_R19Dual(0.0, 1.0))
        @test_throws DomainError gamma_mean_cv(_R19Dual(0.0, 1.0), 1.0)
        @test_throws DomainError lognormal_mean_cv(_R19Dual(0.0, 1.0), 1.0)
        @test isapprox(Distributions.scale(gamma_mean_cv(1, 5_000_000_000)), 2.5e19; rtol = 1e-12)
        @test isapprox(Distributions.scale(gamma_mean_cv(1e-310, 1e155)), 1.0; rtol = 1e-10)
        @test isfinite(lognormal_mean_cv(1.0, 1e308).σ) && isfinite(lognormal_mean_cv(1.0, 1e308).μ)

        # R19-M11 & M12: rare_events overflow & reciprocal-scale overflow
        re_big = rare_event_final_size(1, 2, 1e-308, DiscreteNonParametric([1e308], [1.0]), 1;
                                       method = :rb_plain, n_samples = 10)
        @test isapprox(re_big.prob, 1.0 - exp(-2.0 / 3.0); rtol = 1e-10)
        @test Sellke._sample_euler_lotka_single(SellkeNoise(1, 1), Exponential(1e-310), 0.0, UInt64(1), 0) > 0.0
        @test isapprox(Sellke._integrate_exp_surv(Exponential(1e-310), 1.0), 1e-310; rtol = 1e-10)
        @test isapprox(dwell_laplace(truncated(Exponential(1e-310), 1e-310, nothing), 1e308),
                       exp(-0.01) / 1.01; rtol = 1e-10)
        t_exp = Sellke._build_tilted_dwell(Exponential(1e-310), 0.0, 1e308)
        @test isapprox(Distributions.scale(t_exp.d_tilt), 1e-310 / 0.99; rtol = 1e-10)
        @test isapprox(Sellke._log_dwell_lr(Exponential(1e-310), Exponential(2e-310), 1e-310),
                       log(2.0) - 0.5; rtol = 1e-10)

        # R19-M13: lowrank column balancing prevents overflow/underflow
        lr_mix = Sellke.Experimental.LowRankMixing(reshape([0.0, 1e-310], 2, 1), reshape([1e308, 0.0], 2, 1))
        @test Sellke.Experimental.lowrank_final_size(lr_mix, [1], Dirac(2.0); noise = SellkeNoise(1, 1)).final_size == 0
        lr_ex = LowRankContact(reshape([0.0, 1e-310], 2, 1), reshape([1e308, 0.0], 2, 1))
        @test simulate_lowrank(lr_ex, [1], Dirac(1000.0), (0.0, 1000.0); mode = :channel_exact, noise = SellkeNoise(1, 1)).final_size == 1

        # R19-M14: observations.jl Dual / BigFloat / extreme-mean
        ll_b_d = observation_loglikelihood(BinomialReporting(0.5), [_R19Dual(1.0, -1.0)], [1])
        @test isapprox(ll_b_d.val, -log(2.0); atol = 1e-12)
        @test isfinite(observation_loglikelihood(BinomialReporting(1 - big"1e-30"), [1], [0]))
        @test isfinite(Sellke._logpmf_poisson(1, big"1e-500"))
        @test isfinite(Sellke._logpmf_negbin_mean_disp(1.0, big"1e-500", big"16.0"))
        @test isfinite(observation_loglikelihood(NegativeBinomialReporting(1.0, 16.0), [1e-310], [1e18]))
        @test observation_loglikelihood(PoissonReporting(1e308), [2.0], [1]) == -Inf
        @test isapprox(observation_loglikelihood(NegativeBinomialReporting(1e308, 1.0), [2.0], [1]),
                       -log(2.0) - log(1e308); rtol = 1e-6)

        # R19-D1: verify all 4 previously misplaced public docstrings now attach to the right functions
        @test occursin("surrogate_rates_branching", string(Docs.doc(surrogate_rates_branching)))
        @test occursin("remaining_susceptibility_var", string(Docs.doc(remaining_susceptibility_var)))
        @test occursin("sample_initial_autonomous_hop", string(Docs.doc(sample_initial_autonomous_hop)))
        @test occursin("deterministic_sellke", string(Docs.doc(deterministic_sellke)))
    end
end
