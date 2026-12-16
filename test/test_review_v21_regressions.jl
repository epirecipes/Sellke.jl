using Test
using Sellke
using Catalyst
using Distributions
using SpecialFunctions
using SciMLBase
using JumpProcesses
using RecipesBase
using Random

# Exact ForwardDiff 1.5.0 semantics Dual (`==` and `iszero` check BOTH val & der; `<` is lexicographical)
struct _R21Dual <: Real
    val::Float64
    der::Float64
end
_R21Dual(x::_R21Dual) = x
_R21Dual(x::Real) = _R21Dual(Float64(x), 0.0)
Base.convert(::Type{_R21Dual}, x::_R21Dual) = x
Base.convert(::Type{_R21Dual}, x::Real) = _R21Dual(Float64(x), 0.0)
Base.promote_rule(::Type{_R21Dual}, ::Type{<:Real}) = _R21Dual
Base.float(x::_R21Dual) = x
Base.Float64(x::_R21Dual) = throw(MethodError(Float64, (x,)))
Base.zero(::Type{_R21Dual}) = _R21Dual(0.0, 0.0)
Base.one(::Type{_R21Dual}) = _R21Dual(1.0, 0.0)
Base.iszero(x::_R21Dual) = iszero(x.val) && iszero(x.der)
Base.isone(x::_R21Dual) = isone(x.val) && iszero(x.der)
Base.isfinite(x::_R21Dual) = isfinite(x.val)
Base.isnan(x::_R21Dual) = isnan(x.val)
Base.isinf(x::_R21Dual) = isinf(x.val)
Base.isinteger(x::_R21Dual) = isinteger(x.val) && iszero(x.der)
Base.isless(a::_R21Dual, b::_R21Dual) = a.val < b.val || (a.val == b.val && a.der < b.der)
Base.:<(a::_R21Dual, b::_R21Dual) = isless(a, b)
Base.:<=(a::_R21Dual, b::_R21Dual) = isless(a, b) || (a.val == b.val && a.der == b.der)
Base.:(==)(a::_R21Dual, b::_R21Dual) = a.val == b.val && a.der == b.der
Base.:+(a::_R21Dual, b::_R21Dual) = _R21Dual(a.val + b.val, a.der + b.der)
Base.:-(a::_R21Dual, b::_R21Dual) = _R21Dual(a.val - b.val, a.der - b.der)
Base.:-(a::_R21Dual) = _R21Dual(-a.val, -a.der)
Base.:*(a::_R21Dual, b::_R21Dual) = _R21Dual(a.val * b.val, a.der * b.val + a.val * b.der)
Base.:/(a::_R21Dual, b::_R21Dual) = _R21Dual(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.inv(a::_R21Dual) = _R21Dual(inv(a.val), -a.der / (a.val * a.val))
Base.abs(a::_R21Dual) = a.val >= 0.0 ? a : -a
Base.sqrt(a::_R21Dual) = _R21Dual(sqrt(a.val), a.der / (2.0 * sqrt(a.val)))
Base.exp(a::_R21Dual) = (e = exp(a.val); _R21Dual(e, e * a.der))
Base.expm1(a::_R21Dual) = _R21Dual(expm1(a.val), exp(a.val) * a.der)
Base.log(a::_R21Dual) = _R21Dual(log(a.val), a.der / a.val)
Base.log1p(a::_R21Dual) = _R21Dual(log1p(a.val), a.der / (1.0 + a.val))
Base.:^(a::_R21Dual, b::_R21Dual) = _R21Dual(a.val^b.val, a.val^b.val * (b.der * log(a.val) + b.val * a.der / a.val))
Base.:^(a::_R21Dual, n::Integer) = n == 0 ? one(_R21Dual) : (n == 1 ? a : _R21Dual(a.val^n, n * a.val^(n - 1) * a.der))
SpecialFunctions.loggamma(a::_R21Dual) = _R21Dual(SpecialFunctions.loggamma(a.val), SpecialFunctions.digamma(a.val) * a.der)
SpecialFunctions.erfc(a::_R21Dual) = _R21Dual(SpecialFunctions.erfc(a.val), -(2.0 / sqrt(π)) * exp(-a.val * a.val) * a.der)
SpecialFunctions.logerfc(a::_R21Dual) = _R21Dual(SpecialFunctions.logerfc(a.val), -(2.0 / sqrt(π)) * exp(-a.val * a.val - SpecialFunctions.logerfc(a.val)) * a.der)

@testset "Round 21 Review Regressions" begin
    @testset "Batch 1: Observations, Laplace, Diagnostics, Distributions, Rare Events & Experimental" begin
        # R21-H1: _logpmf_negbin_logmean y > 1024 uses _stirling_B & handles log_μ = Inf, ϕ = Inf
        ll_nb1025 = observation_loglikelihood(NegativeBinomialReporting(2.0, 1e9), [1e308], [1025])
        @test isfinite(ll_nb1025) && isapprox(ll_nb1025, -6.891660748295759e11; rtol = 1e-10)
        @test Sellke._logpmf_negbin_logmean(5, Inf, 1e6) == -Inf
        @test isapprox(Sellke._logpmf_negbin_logmean(5, log(3.0), Inf), logpdf(Poisson(3.0), 5); rtol = 1e-12)

        # R21-H2: DegreePGF(Binomial) Dual p=1 at H=40/800/Inf, DiscreteNonParametric zero Dual, excess_degree_pgf Dual, Gamma/Tweedie Inf & large H
        d_b1 = DegreePGF(Binomial(1, _R21Dual(1.0, 1.0); check_args = false))
        s40 = survival_laplace(d_b1, 40.0)
        @test isapprox(s40.val, exp(-40.0); rtol = 1e-12) && isapprox(s40.der, exp(-40.0) - 1.0; rtol = 1e-12)
        sd40 = survival_laplace_deriv(d_b1, 40.0)
        @test isapprox(sd40.val, -exp(-40.0); rtol = 1e-12) && isapprox(sd40.der, -exp(-40.0); rtol = 1e-12)
        s_inf = survival_laplace(d_b1, Inf)
        @test s_inf.val == 0.0 && isapprox(s_inf.der, -1.0; atol = 1e-12)
        d_b10 = DegreePGF(Binomial(10, _R21Dual(1.0, 1.0); check_args = false))
        @test isapprox(effective_hazard(d_b10, 800.0).val, 10.0; atol = 1e-12)
        @test isapprox(remaining_susceptibility_var(d_b10, 800.0).val, 0.0; atol = 1e-12)
        d_b2 = DegreePGF(Binomial(2, _R21Dual(1.0, 1.0); check_args = false))
        @test isfinite(Sellke._survival_laplace_d2(d_b2, 40.0).val) && isfinite(Sellke._survival_laplace_d2(d_b2, 40.0).der)
        # C21-L1: zero-weight constant Dual atom in DiscreteNonParametric
        d_dnp0 = DegreePGF(DiscreteNonParametric([1.0, 100.0], [_R21Dual(0.0, 0.0), _R21Dual(1.0, 0.0)]; check_args = false))
        @test isapprox(effective_hazard(d_dnp0, 8.0).val, 100.0; rtol = 1e-12)
        @test isapprox(remaining_susceptibility_var(d_dnp0, 8.0).val, 0.0; atol = 1e-12)
        # C21-L2: excess_degree_pgf works with Dual parameter
        ed = excess_degree_pgf(DegreePGF(Binomial(3, _R21Dual(0.3, 1.0); check_args = false)), 0.5)
        @test isfinite(ed.val) && isfinite(ed.der) && ed.der < 0.0
        # C21-L3 & X21-L3: Gamma/Tweedie at H=Inf with Dual & large H/k overflow
        gf_inf = survival_laplace(GammaFrailty(_R21Dual(2.0, 1.0)), Inf)
        @test gf_inf.val == 0.0 && gf_inf.der == 0.0
        tf_inf = survival_laplace(TweedieFrailty(_R21Dual(0.3, 1.0), 2.0), Inf)
        @test isapprox(tf_inf.val, 0.3; atol = 1e-12) && isapprox(tf_inf.der, 1.0; atol = 1e-12)
        @test isapprox(effective_hazard(GammaFrailty(1e308; mean_a = 1.0), 1.5e308), 0.4; rtol = 1e-12)

        # R21-H3: _log_incbeta_ad & Poisson large-shape complement, left-tail, cancellation-free derivatives
        lp_left = Sellke._logcdf_inclusive_ad(Binomial(10_000, _R21Dual(0.5, 1.0)), 4500.0)
        @test isapprox(lp_left.val, logcdf(Binomial(10_000, 0.5), 4500); rtol = 1e-10) && isfinite(lp_left.der)
        nb_comp = Sellke._logccdf_ad(NegativeBinomial(500, _R21Dual(1e-17, 1.0)), 5e19)
        @test isapprox(nb_comp.val, logccdf(NegativeBinomial(500, 1e-17), 5e19); rtol = 1e-10) && isfinite(nb_comp.der)
        p_1e15 = Sellke._logccdf_ad(Poisson(_R21Dual(1e15, 1.0)), 1e15)
        @test isapprox(p_1e15.der, 2.5231325644105962e-8; rtol = 1e-8)
        b_1e15 = Sellke._logccdf_ad(Binomial(2 * 10^15 + 1, _R21Dual(0.5, 1.0)), 1e15)
        @test isapprox(b_1e15.der, 7.136496464611088e7; rtol = 1e-8)
        # Constant z with huge df_dz does not produce Inf * 0 = NaN
        ib_safe = Sellke._log_incbeta_ad(2e-306, 1.0, _R21Dual(1000.0, 1.0), 1e308)
        @test !isnan(ib_safe.val) && !isnan(ib_safe.der)

        # R21-H4: Affine discrete dwells (σ>0 & σ<0), founder censoring cutoff, and rate-sum overflow in path LL
        @test isapprox(Sellke._logccdf_ad(1.0 + 0.1 * Poisson(3.0), 1.2, 0.0), logccdf(Poisson(3.0), 2); atol = 1e-12)
        @test isapprox(Sellke._logccdf_ad(0.1 * Poisson(3.0), 0.3, 0.0), logccdf(Poisson(3.0), 2); atol = 1e-12)
        @test isapprox(Sellke._logccdf_ad(2.0 + (-0.1) * Binomial(5, 0.5), 1.7, 0.0), log(0.5); atol = 1e-12)
        @test isapprox(Sellke._logccdf_ad(2.0 + (-0.1) * Binomial(5, 0.5), 1.7, 1e-9), log(0.5); atol = 1e-12)
        gs_f = (policy = :competing, rx_idxs = [1], dists = Any[DiscreteNonParametric([0.4, 5.0], [0.5, 0.5])],
                branch_rx_idxs = Int[], branch_probs = Float64[], branch_dists = Any[],
                ext_rx_idxs = Int[], ext_dists = Any[])
        @test isapprox(Sellke._score_autonomous_censored(gs_f, 100.3 - (100.0 - 0.1), 0.1, Float64;
                                                         t_ent = 100.0 - 0.1, t_end = 100.3, t0_founder = 100.0),
                       log(0.5); atol = 1e-12)
        r2 = @reaction_network begin
            a, S + I --> 2I
            b, S + I --> R + I
            g, I --> R
        end
        p3 = SellkeProblem(r2, [:S => 1, :I => 1, :R => 0], (0.0, 1e-310), [:a => 1e308, :b => 1e308, :g => 1.0])
        s3 = solve(p3, SellkeIndividual(); save_events = true)
        @test isapprox(loglikelihood_jump_path(s3), -0.02; rtol = 1e-12)
        @test isapprox(loglikelihood_jump_path(s3; net_jump = true), -0.02; rtol = 1e-12)
        @test isapprox(loglikelihood_sellke_path(s3), -0.02; rtol = 1e-12)

        # R21-M1: Censored affine discrete lower-bound atom
        @test isapprox(Sellke._atom_prob_comp(censored(1.0 + 0.1 * Poisson(3.0); lower = 1.2), 1.2), cdf(Poisson(3.0), 2); rtol = 1e-12)
        w_cens, _ = Sellke._prior_interval_mass_and_sample(censored(1.0 + 0.1 * Poisson(3.0); lower = 1.2), 0.0, Inf, 0.5)
        @test isapprox(w_cens, 1.0; atol = 1e-12)

        # R21-L1: dsa_survival_curve does not underflow on prevfloat(2.0), 2.0
        dsa = Sellke.Experimental.dsa_survival_curve(Sellke.Experimental.DSASpec(1.0, 1.0, 0.1), [prevfloat(2.0), 2.0, 3.0])
        @test length(dsa.S) == 3 && all(isfinite, dsa.S)

        # R21-L2: _build_tilted_dwell Weibull exp(log(θ0) + tf)
        td = Sellke._build_tilted_dwell(Weibull(2.0, 1e-308), 1.0, 720.0)
        @test isfinite(Distributions.scale(td.d_tilt)) && isapprox(Distributions.scale(td.d_tilt), 49207.00930263816; rtol = 1e-10)
    end

    @testset "Batch 2: Volterra, Converters, Low-Rank, Discrete Methods, Waning, Plotting, Deterministic & Tree" begin
        # R21-H6: Volterra exact Dirac boundary & overflowing source-rate sums
        rv = @sellke_network begin
            ~ Dirac(nextfloat(1.0)), I --> A
            ~ Exponential(1.0), I --> B
        end
        pv = SellkeProblem(rv, [:I => 100, :A => 0, :B => 0], (0.0, 2.0), [])
        v1 = to_volterra_flln(remake(pv; tspan = (0.0, 1.0)); dt = 1.0).u[end]
        @test v1[2] == 0.0 && isapprox(v1[1], 100.0 * exp(-1.0); rtol = 1e-12)
        v2 = to_volterra_flln(pv; dt = 1.0).u[end]
        @test isapprox(sum(v2), 100.0; atol = 1e-10) && v2[2] > 30.0
        r2 = @reaction_network begin
            a, S + I --> 2I
            b, S + I --> R + I
            g, I --> R
        end
        p2 = SellkeProblem(r2, [:S => 1, :I => 1, :R => 0], (0.0, 1e-308), [:a => 1e308, :b => 1e308, :g => 1.0])
        q2 = remake(p2; p = [:a => 1.0, :b => 1.0, :g => 1e-308], tspan = (0.0, 1.0))
        @test isapprox(to_volterra_flln(p2; dt = 1e-308).u[end], to_volterra_flln(q2; dt = 1.0).u[end]; rtol = 1e-10)
        @test to_volterra_fclt(p2; dt = 1e-308, n_paths = 4)[:S].sd[end] > 0.0

        # R21-H7 & R21-M2: maxevents rejected in ChainBinomial/JumpProcesses, JumpProcesses error text, _is_exact_erlang Inf rate, chain-binomial time tracking
        rn = @reaction_network begin
            b, S + I --> 2I
            g, I --> R
        end
        p = SellkeProblem(rn, [:S => 2, :I => 1, :R => 0], (0.0, 1.0), [:b => 1.0, :g => 0.0])
        @test_throws ArgumentError solve(p, SellkeChainBinomial(hazard_mode = :probability); maxevents = 0)
        @test_throws ArgumentError solve(p, Direct(); seed = 5, maxevents = 0)
        err_jtt = try solve(p, Direct(); save_transmission_tree = true); nothing catch e; e end
        @test err_jtt isa ArgumentError && !occursin("SellkeHybrid", err_jtt.msg)
        @test !Sellke._is_exact_erlang(Gamma(2.0, 5.5e-309)).ok
        @test !Sellke._is_exact_erlang(Erlang(2, 1e-310)).ok
        rt = @reaction_network begin
            2 * (t - 1e15), A --> B
        end
        pt = SellkeProblem(rt, [:A => 5, :B => 0], (1e15, 1e15 + 1.0), [])
        @test solve(pt, SellkeChainBinomial(dt = 0.5, hazard_mode = :probability); seed = 1).u == [[5, 0], [5, 0], [0, 5]]
        dp_r = DiscreteProblem(p; hazard_mode = :probability)
        dr_r = remake(dp_r; tspan = (-1.0, 0.0))
        v_r = similar(dr_r.u0)
        dr_r.f(v_r, dr_r.u0, dr_r.p, 0.0)
        @test v_r == [0, 3, 0]

        # R21-H8: lowrank_epn extreme balancing, simultaneous crossings, EPN/correlated-traits overflow, activity_driven_contact
        lr1 = LowRankContact([0.0; 1e-310;;], [1e308; 1e-308;;])
        t_lr1 = simulate_lowrank(lr1, [1], Dirac(1e4), (0.0, 1e3); mode = :channel_exact).infection_times
        @test isfinite(t_lr1[2]) && isapprox(t_lr1[2], 279.128203079608; rtol = 1e-6)
        lr2 = LowRankContact([0.0; 2.0;;], [1e308; 0.0;;])
        @test isinf(simulate_lowrank(lr2, [1], Dirac(1.0), (0.0, 1e-310); mode = :single_threshold).infection_times[2])
        ns_lr = SellkeNoise(1, 1)
        w_sim = [0.0; [draw_exp(ns_lr, LANE_Q_IND, i, 1, 1) for i in 2:3];;]
        s_sim = simulate_lowrank(LowRankContact(w_sim, [1.0; 0.0; 0.0;;]), [1], Dirac(1.0), (0.0, 2.0); saveat = [1.0])
        @test s_sim.infection_times == [0.0, 1.0, 1.0] && s_sim.S == [0]
        @test build_epn(complete_network(2; weight = 2.0), Dirac(1e-310); β = 1e308).n_edges == 0
        fs_ct = final_size_correlated_traits(DiscreteTraitMixture([1.0], [1.0], [4.0]), 1, 1, 1e308, Dirac(1e-310))
        @test fs_ct.final_size == 0 && isapprox(fs_ct.total_hazard, 0.02; rtol = 1e-12)
        @test isapprox(draw_correlated_traits(DiscreteTraitMixture([0.5, 0.5], [1e100, 2e100], [1e100, 2e100]), 5).emp_corr, 1.0; atol = 1e-12)
        @test all(>(0.0), activity_driven_contact([1e162, 1e162]; β = nextfloat(0.0)).W_sus)

        # R21-M3: waning saveat independence & ω == 0 at Inf
        @test ExponentialWaning(0.0)(Inf) == 0.0
        @test DelayedExponentialWaning(1.0, 0.0)(Inf) == 0.0
        kern = t -> exp(-((t - 0.125) / 0.003)^2)
        sw1 = simulate_waning(1, 1, 1000.0, Dirac(1.0), ExponentialWaning(0.0), (0.0, 0.25); infectivity = kern, saveat = nothing)
        sw2 = simulate_waning(1, 1, 1000.0, Dirac(1.0), ExponentialWaning(0.0), (0.0, 0.25); infectivity = kern, saveat = 0.005)
        @test sw1.S_naive[end] == 0 && sw2.S_naive[end] == 0

        # R21-M4: discrete_methods docstrings, covariance DF==0, log-space exp*dt, zero reward score
        doc_ord = string(Base.Docs.doc(Base.Docs.Binding(Sellke, :build_discrete_sir_oracle)))
        @test occursin("build_discrete_sir_oracle", doc_ord) && !occursin("No documentation found", doc_ord)
        o_ex = build_discrete_sir_oracle(1, 1, 1.6e-305, 8e-306; dt = 1e308)
        @test isapprox(maximum(abs, o_ex.dP[:β]), 1.8339372920888436e-40; rtol = 1e-10)
        @test isapprox(maximum(abs, o_ex.dP[:γ]), 7.335749168355374e-40; rtol = 1e-10)
        @test isapprox(discrete_weak_derivative_gradient(1, 1, 1.6e-305, 0.0, 1; dt = 1e308, n_replicates = 1).gradient,
                       1.8339372920888436e-40; rtol = 1e-10)
        @test discrete_score_gradient(4, 4, 1e-310, 0.0, 1; dt = 1e308, n_replicates = 5, f = x -> 0.0).gradient == 0.0
        cov_ov = discrete_fluctuation_covariance(0.5, 1e-323, 4.0, 0.0, 670)
        @test all(==(0.0), cov_ov.cov[end][3, :]) && all(==(0.0), cov_ov.cov[end][:, 3])

        # R21-L3: plotting integer selector, qmc_ensemble scaled mean, _FenwickPool overflow rescaling
        @eval RecipesBase is_key_supported(::Symbol) = true
        s_pl = solve(p, SellkeIndividual())
        r_pl = RecipesBase.apply_recipe(Dict{Symbol, Any}(:species => [1]), s_pl)
        @test r_pl[1].args == (s_pl.t, [u[1] for u in s_pl.u])
        qm_ov = qmc_ensemble(p, x -> 1e308, 4; n_shifts = 2)
        @test isapprox(qm_ov.mean, 1e308; rtol = 1e-12) && qm_ov.se == 0.0
        fp = Sellke._FenwickPool()
        Sellke._fenwick_insert!(fp, 1, 1e308)
        Sellke._fenwick_insert!(fp, 2, 1e308)
        @test Sellke._fenwick_sample(fp, 0.1) == 1
    end

    @testset "Batch 3: FinalSize, DSL, Solvers, Interventions, Network, Adapter & Problem" begin
        # R21-H9: LocationScale ±Inf bounds & subnormal _fs_safe_prod4
        @test Sellke._prior_interval_mass_and_sample(LocationScale(0.0, 1e-310, Binomial(1, 0.5)), 1.0, 2.0, 0.5)[1] == 0.0
        @test Sellke._prior_interval_mass_and_sample(LocationScale(3.0, -1e-310, Binomial(1, 0.5); check_args = false), 1.0, 2.0, 0.5)[1] == 0.0
        @test Sellke._prior_interval_mass_and_sample(LocationScale(1e200, 1e-200, Poisson(5.0)), 0.0, 0.5e200, 0.5)[1] == 0.0
        @test Sellke._prior_interval_mass_and_sample(LocationScale(1e200, -1e-200, Poisson(5.0); check_args = false), 0.0, Inf, 0.5)[1] == 1.0
        @test isapprox(Sellke._fs_safe_prod4(1e308, 1.0, 1e-162, 3e-162), 3e-16; rtol = 1e-12)

        # R21-H10: @branch _safe_scaled_prod 0*Inf & subnormal weights
        @test Sellke._safe_scaled_prod(0.0, Inf, log(5.0)) == 0.0
        rb = @sellke_network begin
            @branch I begin
                w1, ~ Exponential(m1), I --> A
                w2, ~ Exponential(m2), I --> B
            end
        end
        ab = adapt_reaction_system(rb)
        f_sub = compile_propensities(ab, [:w1 => nextfloat(0.0), :w2 => nextfloat(0.0), :m1 => 1.0, :m2 => 1.0])
        @test isapprox(f_sub([1.0, 0.0, 0.0], 0.0), [0.5, 0.5]; rtol = 1e-12)

        # R21-H11: group_h_scale on horizon termination & multi-outcome overflow
        r2 = @reaction_network begin
            a, S + I --> 2I
            b, S + I --> R + I
            g, I --> R
        end
        p_t = SellkeProblem(r2, [:S => 1, :I => 1, :R => 0], (0.0, 1e-310), [:a => 1e308, :b => 1e308, :g => 1.0])
        for alg in (SellkeIndividual(), SellkeOrderStat())
            @test isapprox(solve(p_t, alg).final_pressure[:S], 0.02; rtol = 1e-12)
        end
        r3 = @reaction_network begin
            a1, S + I --> 2I
            a2, S + I --> 2I
            b, S + I --> R + I
            g, I --> R
        end
        p_ov3 = SellkeProblem(r3, [:S => 1, :I => 1, :R => 0], (0.0, 1e-305), [:a1 => 1e308, :a2 => 1e308, :b => 1e308, :g => 0.1])
        for alg in (SellkeIndividual(), SellkeOrderStat(), SellkeDiscrete(1e-308))
            @test solve(p_ov3, alg).retcode == SciMLBase.ReturnCode.Success
        end

        # R21-M5: discrete infinite-horizon TwicePrecision alignment, prevfloat(1.0) probability tick, MaxIters state recording & absorbed runs
        rn = @reaction_network begin
            b, S + I --> 2I
            g, I --> R
        end
        p_base = SellkeProblem(rn, [:S => 50, :I => 1, :R => 0], (0.0, 0.4), [:b => 0.05, :g => 0.0])
        s_fin = solve(p_base, SellkeDiscrete(0.1; hazard_mode = :probability); saveat = [0.2, 0.3, nextfloat(0.3)], maxevents = 1000)
        s_inf = solve(remake(p_base; tspan = (0.0, Inf)), SellkeDiscrete(0.1; hazard_mode = :probability); saveat = [0.2, 0.3, nextfloat(0.3)], maxevents = 1000)
        @test s_fin[:S] == s_inf[:S]
        p_pr = SellkeProblem(rn, [:S => 2, :I => 1, :R => 0], (0.0, prevfloat(1.0)), [:b => 1.0, :g => 0.0])
        @test solve(p_pr, SellkeDiscrete(hazard_mode = :probability); saveat = [prevfloat(1.0)])[:S] == [2]
        @test solve(p_pr, SellkeChainBinomial(hazard_mode = :probability); saveat = [prevfloat(1.0)]).u == [[2, 1, 0]]
        s_wm1 = solve(SellkeProblem(rn, [:S => 10, :I => 10, :R => 0], (0.0, 5.0), [:b => 2.0, :g => 0.0]),
                      SellkeDiscrete(dt = 1.0); maxevents = 1, save_events = true)
        @test s_wm1.retcode == SciMLBase.ReturnCode.MaxIters && s_wm1.n_events == 1 && s_wm1.u[end][1] == 9
        s_net0 = solve(SellkeProblem(rn, [:S => 1, :I => 1, :R => 0], (0.0, 5.0), [:b => 1.0, :g => 0.0]),
                       SellkeDiscrete(dt = 1.0; hazard_mode = :probability, contact = complete_network(2; weight = 1.0)); maxevents = 0)
        @test s_net0.retcode == SciMLBase.ReturnCode.MaxIters && s_net0.t == [0.0]

        # R21-M6: SellkeHybrid outcome evaluation before removing exiting infective & non-eager MaxIters
        rn_h = @sellke_network begin
            ~ Dirac(0.5), I --> E
            ~ Dirac(2.0), E --> R
        end
        s_h1 = solve(SellkeProblem(rn_h, [:I => 1, :E => 0, :R => 0], (0.0, 1.0), []), SellkeHybrid(); maxevents = 1)
        @test s_h1.retcode == SciMLBase.ReturnCode.Success && s_h1.t[end] == 1.0
        rn_hi = @sellke_network begin
            @species I(t) [infectivity = Dirac(2.0)]
            b1 * I, I --> R1
            b2 * I, I --> R2
        end
        s_hi = solve(SellkeProblem(rn_hi, [:I => 1, :R1 => 0, :R2 => 0], (0.0, 10.0), [:b1 => 1.0, :b2 => 1.0]), SellkeHybrid())
        @test s_hi.retcode == SciMLBase.ReturnCode.Success && s_hi[:I][end] == 0

        # R21-M7: zero baseline ScaleEffect overflow -> 0.0
        iv0 = InterventionProgram([scale_param(:b, 1e200; during = (1, 2)), scale_param(:b, 1e200; during = (1, 2))])
        @test compile_interventions(iv0, Dict(:b => 0.0))[1].updates == [:b => 0.0]

        # R21-M8: MultiLayer empty group in probability mode
        ml_empty = MultiLayer(2, [(groups = [[1, 2], Int[]], β = 0.5, freq_dep = true)])
        @test solve(SellkeProblem(rn, [:S => 1, :I => 1, :R => 0], (0.0, 2.0), [:b => 1.0, :g => 0.0]),
                    SellkeDiscrete(hazard_mode = :probability, contact = ml_empty)).retcode == SciMLBase.ReturnCode.Success

        # R21-L4: resolve_parameters docstring, sol(NaN), empty sol.t observables, huge Float64 u0
        doc_rp = string(Base.Docs.doc(Base.Docs.Binding(Sellke, :resolve_parameters)))
        @test occursin("resolve_parameters", doc_rp) && !occursin("No documentation found", doc_rp)
        s_nan = solve(SellkeProblem(rn, [:S => 2, :I => 1, :R => 0], (0.0, 1.0), [:b => 0.5, :g => 0.1]), SellkeIndividual())
        @test_throws DomainError s_nan(NaN)
        @test_throws DomainError solve(SellkeProblem(rn, [:S => 2, :I => 1, :R => 0], (0.0, 1.0), [:b => 0.5, :g => 0.1]), SellkeRTC())(NaN)
        @test_throws Sellke.AdapterError SellkeProblem(rn, [:S => 1e20, :I => 1, :R => 0], (0.0, 1.0), [:b => 0.5, :g => 0.1])
        ro_obs = @sellke_network begin
            @observables begin
                Tot ~ S + I + R
            end
            b, S + I --> 2I
            g, I --> R
        end
        s_empty = solve(SellkeProblem(ro_obs, [:S => 2, :I => 1, :R => 0], (0.0, 2.0), [:b => 0.5, :g => 0.1]),
                        SellkeHybrid(interventions = [ScheduledIntervention(1.0, [:b => 0.2])]); saveat = Float64[])
        @test isempty(s_empty[:Tot])
    end
end
