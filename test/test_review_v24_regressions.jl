using Test
using Sellke
using Distributions
using Catalyst
using Graphs
using SciMLBase
using SpecialFunctions

# Local minimal Dual matching ForwardDiff 1.5.0 semantics:
# iszero/== check BOTH value and partial; </<= are lexicographical on value then partial.
struct _R24Dual <: Real
    v::Float64
    d::Float64
end
_R24Dual(x::Real) = _R24Dual(Float64(x), 0.0)
_R24Dual(x::_R24Dual) = x
Base.float(x::_R24Dual) = x
Base.Float64(x::_R24Dual) = x.v
Base.promote_rule(::Type{_R24Dual}, ::Type{T}) where {T <: Real} = _R24Dual
Base.convert(::Type{_R24Dual}, x::_R24Dual) = x
Base.convert(::Type{_R24Dual}, x::Real) = _R24Dual(Float64(x), 0.0)
Base.zero(::Type{_R24Dual}) = _R24Dual(0.0, 0.0)
Base.one(::Type{_R24Dual}) = _R24Dual(1.0, 0.0)
Base.iszero(x::_R24Dual) = iszero(x.v) && iszero(x.d)
Base.isfinite(x::_R24Dual) = isfinite(x.v)
Base.isinf(x::_R24Dual) = isinf(x.v)
Base.isnan(x::_R24Dual) = isnan(x.v)
Base.isinteger(x::_R24Dual) = isinteger(x.v)
Base.:(==)(a::_R24Dual, b::_R24Dual) = a.v == b.v && a.d == b.d
Base.:(==)(a::_R24Dual, b::Real) = a.v == b && iszero(a.d)
Base.:(==)(a::Real, b::_R24Dual) = a == b.v && iszero(b.d)
Base.:(<)(a::_R24Dual, b::_R24Dual) = a.v < b.v || (a.v == b.v && a.d < b.d)
Base.:(<)(a::_R24Dual, b::Real) = a < _R24Dual(b)
Base.:(<)(a::Real, b::_R24Dual) = _R24Dual(a) < b
Base.:(<=)(a::_R24Dual, b::_R24Dual) = a < b || a == b
Base.:(<=)(a::_R24Dual, b::Real) = a <= _R24Dual(b)
Base.:(<=)(a::Real, b::_R24Dual) = _R24Dual(a) <= b
Base.abs(a::_R24Dual) = a.v < 0.0 ? _R24Dual(-a.v, -a.d) : _R24Dual(a.v, a.d)
Base.:(+)(a::_R24Dual, b::_R24Dual) = _R24Dual(a.v + b.v, a.d + b.d)
Base.:(-)(a::_R24Dual) = _R24Dual(-a.v, -a.d)
Base.:(-)(a::_R24Dual, b::_R24Dual) = _R24Dual(a.v - b.v, a.d - b.d)
Base.:(*)(a::_R24Dual, b::_R24Dual) = _R24Dual(a.v * b.v, a.v * b.d + a.d * b.v)
Base.:(/)(a::_R24Dual, b::_R24Dual) = _R24Dual(a.v / b.v, (a.d * b.v - a.v * b.d) / (b.v * b.v))
Base.inv(a::_R24Dual) = _R24Dual(inv(a.v), -a.d / (a.v * a.v))
Base.sqrt(a::_R24Dual) = _R24Dual(sqrt(a.v), a.d / (2.0 * sqrt(a.v)))
Base.exp(a::_R24Dual) = (e = exp(a.v); _R24Dual(e, e * a.d))
Base.expm1(a::_R24Dual) = _R24Dual(expm1(a.v), exp(a.v) * a.d)
Base.log(a::_R24Dual) = _R24Dual(log(a.v), a.d / a.v)
Base.log1p(a::_R24Dual) = _R24Dual(log1p(a.v), a.d / (1.0 + a.v))
Base.:(^)(a::_R24Dual, b::_R24Dual) = exp(b * log(a))
Base.:(^)(a::_R24Dual, n::Integer) = _R24Dual(a.v^n, n * a.v^(n - 1) * a.d)
Base.ldexp(a::_R24Dual, e::Integer) = _R24Dual(ldexp(a.v, e), ldexp(a.d, e))
SpecialFunctions.loggamma(x::_R24Dual) = _R24Dual(SpecialFunctions.loggamma(x.v), SpecialFunctions.digamma(x.v) * x.d)
Sellke._primal_f64(x::_R24Dual) = x.v
Sellke._primal_val(x::_R24Dual) = x.v

@testset "Round 24 Regressions" begin

    # -----------------------------------------------------------------------
    # Batch 1: Core Math (distributions, laplace, diagnostics, ncp, rare_events, dsl, interventions, contact)
    # -----------------------------------------------------------------------
    @testset "R24-H16: Truncated shifted-lattice normalizer snaps endpoints" begin
        d_shift = truncated(0.0 + DiscreteUniform(1, 2), 1.0 - 1e-13, 2.0 + 1e-13)
        @test isapprox(Sellke._trunc_total_mass(d_shift), 1.0; atol = 1e-12)
        p1 = exp(Sellke._log_atom_prob_comp(d_shift, 1.0))
        p2 = exp(Sellke._log_atom_prob_comp(d_shift, 2.0))
        @test isapprox(p1, 0.5; atol = 1e-12)
        @test isapprox(p2, 0.5; atol = 1e-12)
        @test isapprox(p1 + p2, 1.0; atol = 1e-12)
        noise = SellkeNoise(2401, 1)
        draws = [Sellke.draw_dwell(noise, d_shift, UInt64(k), 1, 1) for k in 1:200]
        @test count(==(1.0), draws) > 50
        @test count(==(2.0), draws) > 50
    end

    @testset "R24-H9: surrogate_rates_competing heavy Pareto tail & Dirac(Inf) stripping" begin
        d_par = 1.0 * Pareto(1.01, 1.0)
        res_single = Sellke.surrogate_rates_competing([d_par, Dirac(Inf)])
        @test length(res_single.rates) == 2
        @test res_single.rates[2] == 0.0
        @test res_single.probs[1] == 1.0 && res_single.probs[2] == 0.0
        @test isapprox(res_single.rates[1], 0.01 / 1.01; rtol = 1e-3)

        # Two competing wrapped Paretos: min is Pareto(2.02, 1.0), mean = 2.02 / 1.02
        res_two = Sellke.surrogate_rates_competing([d_par, 1.0 * Pareto(1.01, 1.0)])
        @test all(isfinite, res_two.rates)
        @test isapprox(res_two.rates[1], res_two.rates[2]; rtol = 1e-3)
        @test isapprox(res_two.rates[1] + res_two.rates[2], 1.02 / 2.02; rtol = 1e-3)
    end

    @testset "R24-M13: weibull_mean_cv sub-1e-162 cv stays finite (Float64 & Dual)" begin
        w_tiny = weibull_mean_cv(2.0, 1e-200)
        @test isfinite(Distributions.shape(w_tiny)) && Distributions.shape(w_tiny) > 1e100
        @test isfinite(Distributions.scale(w_tiny)) && isapprox(Distributions.scale(w_tiny), 2.0; rtol = 1e-12)
        w_dual = weibull_mean_cv(_R24Dual(2.0, 1.0), _R24Dual(1e-200, 0.0))
        @test isfinite(Distributions.shape(w_dual).v) && isfinite(Distributions.shape(w_dual).d)
        @test isfinite(Distributions.scale(w_dual).v) && isapprox(Distributions.scale(w_dual).d, 1.0; rtol = 1e-12)
    end

    @testset "R24-M27: Low-mass truncated discrete window retains atoms" begin
        d_low = truncated(Poisson(100.0), 0, 31)
        atoms = Float64[]
        Sellke._collect_discrete_atoms!(atoms, UnivariateDistribution[d_low], 32.0, 0.0)
        @test 31.0 in atoms
        @test 30.0 in atoms
        noise = SellkeNoise(2402, 1)
        res = Sellke.sample_conditional_residual(noise, d_low, 0.0, UInt64(1), UInt64(1), 1, 1)
        @test isfinite(res) && 0.0 <= res <= 31.0
    end

    @testset "R24-M28: _log_atom_prob_comp(::Censored) snaps lattice endpoint" begin
        d_cens = censored(0.0 + DiscreteUniform(1, 2), lower = 1.0 - 1e-13)
        @test isapprox(exp(Sellke._log_atom_prob_comp(d_cens, 1.0)), 0.5; atol = 1e-12)
        @test isapprox(exp(Sellke._log_atom_prob_comp(d_cens, 2.0)), 0.5; atol = 1e-12)
    end

    @testset "R24-M14: survival_laplace_deriv subnormal mean_a Dual tangent stays finite" begin
        gf = GammaFrailty(2.0; mean_a = _R24Dual(1e-310, 1.0))
        val_g = Sellke.survival_laplace_deriv(gf, _R24Dual(1.0, 0.0))
        @test isfinite(val_g.v) && isfinite(val_g.d)
        tf = TweedieFrailty(0.2, 2.0; mean_active = _R24Dual(1e-310, 1.0))
        val_t = Sellke.survival_laplace_deriv(tf, _R24Dual(1.0, 0.0))
        @test isfinite(val_t.v) && isfinite(val_t.d)
    end

    @testset "R24-M24: laplace_renewal_trajectory zero-atom MultiHitThreshold & subnormal span" begin
        d_zero = censored(Normal(0.0, 1.0), lower = 0.0)  # Continuous with 0.5 point mass at 0
        m = MultiHitThreshold(d_zero)
        traj = laplace_renewal_trajectory(m, 2.0, Exponential(1.0), (0.0, 2.0);
                                          S0 = 0.8, I0 = 0.2, dt = 0.1)
        @test isapprox(traj.S[1] + traj.I[1] + traj.R[1], 1.0; atol = 1e-12)
        @test isapprox(traj.S[1], 0.8 * survival_laplace(m, 0.0); atol = 1e-12)
        @test all(k -> isapprox(traj.S[k] + traj.I[k] + traj.R[k], 1.0; atol = 1e-6), eachindex(traj.t))
        # Tiny subnormal span must not throw in range construction
        traj_tiny = laplace_renewal_trajectory(m, 2.0, Exponential(1.0), (0.0, nextfloat(0.0));
                                               S0 = 0.9, I0 = 0.1, dt = nextfloat(0.0))
        @test length(traj_tiny.t) == 2
        @test all(isfinite, traj_tiny.S)
    end

    @testset "R24-M30: _solve_laplace_fixed_point small-scale accuracy without cancellation" begin
        res_fp = laplace_final_size(HomogeneousSusceptibility(), 1.0 + 1e-8;
                                    s0 = 1.0 - 1e-15, i0 = 1e-15)
        @test isfinite(res_fp.final_size) && res_fp.final_size > 1e-15
        @test res_fp.final_size < 1e-5
    end

    @testset "R24-M31: remaining_susceptibility_var(::MultiHitThreshold) scaled properly" begin
        m_small = MultiHitThreshold(Gamma(2.0, 1e-12))
        v_small = Sellke.remaining_susceptibility_var(m_small, 1e-12)
        @test isfinite(v_small) && isapprox(v_small, -2.5e23; rtol = 1e-12)
        m_weib = MultiHitThreshold(Weibull(2.0, 1e-10))
        v_weib = Sellke.remaining_susceptibility_var(m_weib, 1e-10)
        @test isfinite(v_weib) && isapprox(v_weib, -2e20; rtol = 1e-12)
    end

    @testset "R24-M29: _trunc_logZ_ad deep left-tail truncated dwells stay finite" begin
        d_cont = Normal(0.0, 1.0)
        lz_c = Sellke._trunc_logZ_ad(d_cont, -30.0, -25.0, 0.0, 1.0)
        @test isfinite(lz_c) && lz_c < -300.0
        d_disc = Poisson(100.0)
        lz_d = Sellke._trunc_logZ_ad(d_disc, 0.0, 20.0, 0.0, 1.0)
        @test isfinite(lz_d) && lz_d < -50.0
    end

    @testset "R24-M17: NCP one-sided _from_unconstrained wide-span round-trip" begin
        # b.lo = -1e308, exp(η) = 2.5e308 > floatmax, yet x = b.lo + exp(η) = 1.5e308 IS finite!
        b = Sellke._PriorBijection(-1e308, Inf)
        η = log(1.25e308) + log(2.0)
        x, lj = Sellke._from_unconstrained(b, η)
        @test isfinite(x) && isapprox(x, 1.5e308; rtol = 1e-12) && isfinite(lj)
        η_rt = Sellke._to_unconstrained(b, x)
        @test isapprox(η_rt, η; rtol = 1e-12)
    end

    @testset "R24-M18: _log_dwell_lr Weibull fractional power avoids overflow" begin
        d_prop = Weibull(0.5, 1e-200)
        d_targ = Weibull(0.5, 2e-200)
        lr = Sellke._log_dwell_lr(d_targ, d_prop, 1e200)
        @test isfinite(lr)
    end

    @testset "R24-M15: _safe_scaled_div Dual avoids reciprocal tangent overflow" begin
        q = Sellke._safe_scaled_div(1e-200, _R24Dual(1e-250, 1.0), 0.0)
        @test isfinite(q.v) && isapprox(q.v, 1e50; rtol = 1e-12)
        @test isfinite(q.d) && isapprox(q.d, -1e300; rtol = 1e-12)
    end

    @testset "R24-M16: _exact_sum_f64 preserves subnormal baseline on overflow retry" begin
        xs = [1e308, 1e308, -1e308, -1e308, 1e-320]
        s = Sellke._exact_sum_f64(xs)
        @test s == 1e-320
    end

    @testset "R24-M25: SpatialKernel cell-list subtracts coordinate origin before scaling" begin
        pts = Matrix{Float64}(undef, 2, 70)
        pts[1, 1] = 1e8; pts[2, 1] = 0.0
        pts[1, 2] = 1e8 + 0.5; pts[2, 2] = 0.0
        for i in 3:70
            pts[1, i] = 1e8 + 5.0 * i
            pts[2, i] = 0.0
        end
        sk = SpatialKernel(pts, d -> exp(-d); cutoff = 1.0)
        net = sk.network
        @test any(p -> p[1] == 2, net.out_neighbors[1])
        @test !any(p -> p[1] == 3, net.out_neighbors[1])
    end

    # -----------------------------------------------------------------------
    # Batch 2: convert, volterra, waning, tree, deterministic, discrete_methods, lowrank_epn
    # -----------------------------------------------------------------------
    @testset "R24-H1 & R24-H11: _dist_cv2_safe for LogNormal and near-deterministic Weibull" begin
        d_ln = LogNormal(0.0, 0.5)
        cv2_ln = Sellke._dist_cv2_safe(d_ln, mean(d_ln))
        @test isapprox(cv2_ln, exp(0.25) - 1.0; rtol = 1e-12)
        d_w = Weibull(1e6, 1.0)
        cv2_w = Sellke._dist_cv2_safe(d_w, mean(d_w))
        @test isfinite(cv2_w) && cv2_w > 0.0
        @test isapprox(cv2_w, (pi^2 / 6.0) / 1e12; rtol = 1e-4)
        @test Sellke._moment_matched_erlang(d_w; max_stages = 25).k == 25
    end

    @testset "R24-H2 & R24-L1: Chain binomial checked stoichiometry & stored kwargs validation" begin
        rn_cb = @sellke_network begin
            β * I / (S + I + R), S --> I
            γ, I --> R
        end
        prob_cb = SellkeProblem(rn_cb, [:S => 50, :I => 5, :R => 0], (0.0, 5.0), [:β => 0.4, :γ => 0.2])
        dprob = DiscreteProblem(prob_cb; dt = 1.0)
        dprob_bad = DiscreteProblem(dprob.f, dprob.u0, dprob.tspan, dprob.p;
                                    dt = 1.0, bogus_kwarg_r24 = true)
        @test_throws ArgumentError solve(dprob_bad, SellkeChainBinomial(); seed = 1)
        u_ov = [typemax(Int), 10]
        @test_throws OverflowError Sellke._checked_apply_net!(u_ov, [1 => 1])
    end

    @testset "R24-M2: Equilibrium Erlang expansion handles huge exit rates without stage loss" begin
        rn_eq = @sellke_network begin
            β * I / (S + I + R), S --> I
            ~ Erlang(3, 1e-307), I --> R
        end
        prob_eq = SellkeProblem(rn_eq, [:S => 100, :I => 90, :R => 0], (0.0, 1.0), [:β => 0.1])
        oprob = ODEProblem(prob_eq; initial_condition = :equilibrium, approximate = :erlang)
        @test all(isfinite, oprob.u0)
        @test isapprox(sum(oprob.u0), 190.0; atol = 1e-9)
    end

    @testset "R24-H5, R24-M3, R24-M21: Volterra FLLN endpoint atom exclusion & FCLT late-cohort" begin
        m_v = SellkeProblem(
            @sellke_network(begin
                β * I / (S + I + R), S --> I
                ~ Dirac(1.0), I --> R
            end),
            [:S => 900, :I => 100, :R => 0], (0.0, 2.0), [:β => 0.0]
        )
        flln = to_volterra_flln(m_v; dt = 0.5)
        i_idx = findfirst(==(:I), flln.species_names)
        @test isapprox(flln.u[1][i_idx], 100.0; atol = 1e-12)
        @test isapprox(flln.u[2][i_idx], 100.0; atol = 1e-12)
        @test isapprox(flln.u[3][i_idx], 0.0; atol = 1e-12)
        d_exp = Exponential(1.0)
        dm = Sellke._dist_interval_mass(d_exp, 1e-20, 2e-20, ccdf(d_exp, 1e-20), ccdf(d_exp, 2e-20))
        @test dm > 0.0 && isapprox(dm, 1e-20; rtol = 1e-6)
        m_exp = SellkeProblem(
            @sellke_network(begin
                β * I / (S + I + R), S --> I
                ~ Exponential(1.0), I --> R
            end),
            [:S => 500, :I => 10, :R => 0], (0.0, 40.0), [:β => 1.5]
        )
        fclt = to_volterra_fclt(m_exp; dt = 0.5)
        @test all(isfinite, fclt.sd[:S]) && all(>=(0.0), fclt.sd[:S])
    end

    @testset "R24-M4, R24-M5, R24-M6, R24-M22, R24-M23: Waning kernels, subnormal speed, MaxIters, FLLN" begin
        ew = ExponentialWaning(1e200)
        @test ew(1e-200) > 0.0 && isfinite(ew(1e-200))
        hw = HillWaning(1e200, 3.0)
        @test isapprox(hw(1e200), 0.5; rtol = 1e-12)
        sol_w = simulate_waning(10, 2, 2.0, Exponential(1.0), ExponentialWaning(1.0), (0.0, 2.0);
                                waning_rate_dist = Dirac(1e-310), noise = SellkeNoise(24, 1))
        @test sol_w.retcode == SciMLBase.ReturnCode.Success
        @test all(isfinite, sol_w.t)
        sol_mi = simulate_waning(20, 5, 2.0, Exponential(1.0), ExponentialWaning(1.0), (0.0, 10.0);
                                 noise = SellkeNoise(24, 1), maxevents = 2,
                                 saveat = [0.0, 1.0, 5.0, 10.0])
        @test sol_mi.retcode == SciMLBase.ReturnCode.MaxIters
        @test !isempty(sol_mi.t) && length(sol_mi.t) == length(sol_mi.S_naive)
        wf = waning_flln(0.0, Exponential(1.0), ExponentialWaning(1.0), (0.0, 5.0);
                         S0 = 0.5, I0 = 0.5, dt = 0.1)
        @test all(isfinite, wf.S_naive) && all(>=(0.0), wf.R_waning)
        @test isapprox(wf.S_naive[end] + wf.I[end] + wf.R_waning[end], 1.0; atol = 1e-6)
    end

    @testset "R24-M7: _fenwick_sample unbiased on subnormal weights with scale_exp == 0" begin
        fp = Sellke._FenwickPool(8)
        Sellke._fenwick_insert!(fp, 1, 1e-320)
        Sellke._fenwick_insert!(fp, 2, 1e-320)
        c1 = count(k -> Sellke._fenwick_sample(fp, (k - 0.5) / 100.0) == 1, 1:100)
        c2 = count(k -> Sellke._fenwick_sample(fp, (k - 0.5) / 100.0) == 2, 1:100)
        @test c1 == 50 && c2 == 50
    end

    @testset "R24-L3 & R24-M20: continuum_sellke Float64 u0 sum & qmc_ensemble cancellation" begin
        rn_q = @sellke_network begin
            β * I / (S + I + R), S --> I
            γ, I --> R
        end
        prob_q = SellkeProblem(rn_q, [:S => 20, :I => 2, :R => 0], (0.0, 2.0), [:β => 0.5, :γ => 0.5])
        vals_cycle = [1e308, -1e308, 2.0, 2.0]  # exact mean = 1.0
        toggle = Ref(0)
        f_canc = _ -> begin
            toggle[] += 1
            vals_cycle[mod1(toggle[], 4)]
        end
        res_qmc = qmc_ensemble(prob_q, f_canc, 8; n_shifts = 4, seed = 24)
        @test isfinite(res_qmc.mean) && isfinite(res_qmc.se)
        @test isapprox(res_qmc.mean, 1.0; atol = 1e-6)
    end

    @testset "R24-M8..M12: discrete_methods oracle, gradients, and subnormal competing exit" begin
        # R24-M8: build_discrete_sir_oracle preserves exp(-40) escape probability
        oracle = build_discrete_sir_oracle(2, 1, 80.0, 1.0; N = 3, dt = 1.0)
        row0 = oracle.P[oracle.initial_index, :]
        idx_esc = oracle.state_index[(2, 0, 1)]
        @test row0[idx_esc] > 0.0
        @test isapprox(sum(row0), 1.0; atol = 1e-12)
        # R24-M9: discrete_boundary_gradient avoids overflow in dp / (1 - p) when p = prevfloat(1.0), dp = 1e300
        g_bd = discrete_boundary_gradient([prevfloat(1.0), prevfloat(1.0)], [1e300, 1e300], [1.0, 2.0, 0.0])
        @test isfinite(g_bd.gradient)
        # R24-M10: discrete_score_gradient handles constant 1e308 objective without Inf/NaN
        g_sc = discrete_score_gradient(10, 1, 0.5, 0.5, 3; n_replicates = 4, seed = 24,
                                       f = _ -> 1e308)
        @test isfinite(g_sc.gradient) && isapprox(g_sc.gradient, 0.0; atol = 1e-6)
        # R24-M11: discrete_weak_derivative_gradient handles large hazard without overflow
        g_wd = discrete_weak_derivative_gradient(6, 1, 50.0, 0.5, 3; n_replicates = 4, seed = 24)
        @test isfinite(g_wd.gradient)
        # R24-M12: discrete_competing_exit unbiased on subnormal probabilities (< floatmin(Float64) ≈ 2.225e-308)
        picks2 = [discrete_competing_exit([5e-309, 5e-309], 1e-320, (k - 0.5) / 400.0).dest for k in 1:400]
        @test count(==(1), picks2) == 200 && count(==(2), picks2) == 200
    end

    @testset "R24-H6, R24-H7, R24-H8, R24-M19, R24-L2: lowrank_epn overflow & underflow guards" begin
        # R24-H6: simulate_lowrank active loading sum > floatmax does not produce NaN
        A_big = fill(1.0, 4, 1)
        B_big = fill(1e308, 4, 1)
        lrc = LowRankContact(A_big, B_big)
        sol_lr = simulate_lowrank(lrc, [1, 2], Dirac(1.0), (0.0, 2.0); noise = SellkeNoise(24, 1))
        @test !any(isnan, sol_lr.H)
        @test sol_lr.final_size >= 2
        # R24-H7 & R24-H8: correlated traits with extreme values avoid false infection / underflow
        tr_mix = DiscreteTraitMixture([0.5, 0.5], [1.0, 1e-300], [1e308, 0.0])
        fs_ct = final_size_correlated_traits(tr_mix, 4, 2, 1.0, Dirac(1.0); noise = SellkeNoise(24, 1))
        @test fs_ct.final_size >= 2
        sol_ct = simulate_correlated_traits(tr_mix, 4, 2, 1.0, Dirac(1.0), (0.0, 2.0);
                                            noise = SellkeNoise(24, 1))
        @test !any(isnan, sol_ct.H)
        # R24-L2: draw_correlated_traits emp_eab does not underflow on tiny traits
        tr_sub = DiscreteTraitMixture([1.0], [1e-310], [1e-10])
        dr_sub = draw_correlated_traits(tr_sub, 4; noise = SellkeNoise(24, 1))
        @test dr_sub.emp_eab >= 0.0 && isfinite(dr_sub.emp_eab)
        # R24-M19: MultiLayer EPN preserves global edges when β_global / N would underflow
        ml = MultiLayer(3, [(groups = [[1, 2], [3]], β = 0.0, freq_dep = false)]; β_global = 1e-320)
        epn_ml = build_epn(ml, Dirac(1.0); noise = SellkeNoise(24, 1))
        @test epn_ml.N == 3
    end

    # -----------------------------------------------------------------------
    # Batch 3: Core Solvers (final_size, individual, order_stat, hybrid, network, discrete)
    # -----------------------------------------------------------------------
    @testset "R24-H12 & R24-M26: final_size deep left-tail prior & beta_interval overflow" begin
        d_left = truncated(Normal(0.0, 1.0), -25.0, -20.0)
        w_l, x_l = Sellke._prior_interval_mass_and_sample(d_left, -24.0, -21.0, 0.5)
        @test isfinite(w_l) && w_l > 0.0
        @test -24.0 <= x_l <= -21.0

        rn_bi = @sellke_network begin
            @species S(t) [susceptibility = Dirac(1e-315)]
            β * I, S --> I
            ~ Dirac(1.0), I --> R
        end
        bi = beta_interval(rn_bi, [:S => 3, :I => 1, :R => 0], [:β => 1e308], 2, SellkeNoise(24, 1))
        @test !isnan(bi.lo) && !isnan(bi.hi)
        @test bi.lo <= bi.hi
    end

    @testset "R24-H4, R24-H13, R24-L4, R24-L5: individual & order_stat overflow, rebase, chronic exp" begin
        rn_sirs_ov = @sellke_network begin
            @species S(t) [susceptibility = Dirac(1e-308)]
            @species I(t) [infectivity = Dirac(1e304)]
            β * I, S --> I
            ~ Dirac(10.0), I --> R
            ~ Dirac(0.5), R --> S
        end
        prob_ov = SellkeProblem(rn_sirs_ov, [:S => 4, :I => 2, :R => 0], (0.0, 15.0), [:β => 1e3])
        sol_ind = solve(prob_ov, SellkeIndividual(rebase_interval = 1); seed = 24)
        @test sol_ind.retcode == SciMLBase.ReturnCode.Success
        @test minimum(u[1] for u in sol_ind.u) < 4

        rn_chr = @sellke_network begin
            @species I(t) [infectivity = Dirac(1e308)]
            β * I, S --> R
        end
        prob_chr = SellkeProblem(rn_chr, [:S => 5, :I => 3, :R => 0], (0.0, 1.0), [:β => 1e-305])
        sol_os = solve(prob_chr, SellkeOrderStat(); seed = 24)
        @test sol_os.retcode == SciMLBase.ReturnCode.Success
        @test sol_os.u[end][3] > 0
        sol_ic = solve(prob_chr, SellkeIndividual(); seed = 24)
        @test sol_ic.retcode == SciMLBase.ReturnCode.Success
        @test sol_ic.u[end][3] > 0
    end

    @testset "R24-H10, R24-H14, R24-M1: SellkeHybrid overflow susceptibility, u_eff_exp, & subnormal snap" begin
        # R24-H10: SellkeHybrid QuadratureInversion with overflow susceptibility AND large finite hazard
        rn_hyb_ov = @sellke_network begin
            @species S(t) [susceptibility = Dirac(1e-308)]
            @species I(t) [infectivity = Dirac(1e304)]
            β * (1.0 + 0.1 * sin(t)) * I, S --> I
            ~ Dirac(10.0), I --> R
        end
        prob_ho = SellkeProblem(rn_hyb_ov, [:S => 5, :I => 2, :R => 0], (0.0, 10.0), [:β => 1e3])
        sol_hq = solve(prob_ho, SellkeHybrid(QuadratureInversion()); seed = 24)
        @test sol_hq.retcode == SciMLBase.ReturnCode.Success
        @test sol_hq.u[end][1] < 5

        # Also test strict overflow susceptibility (Dirac(1e-315) so ALL Q_i = e/α == Inf)
        rn_hyb_ov2 = @sellke_network begin
            @species S(t) [susceptibility = Dirac(1e-315)]
            @species I(t) [infectivity = Dirac(1e304)]
            β * (1.0 + 0.1 * sin(t)) * I, S --> I
            ~ Dirac(1e10), I --> R
        end
        prob_ho2 = SellkeProblem(rn_hyb_ov2, [:S => 3, :I => 2, :R => 0], (0.0, 1e9), [:β => 1e3])
        sol_hq2 = solve(prob_ho2, SellkeHybrid(QuadratureInversion()); seed = 24)
        @test sol_hq2.retcode == SciMLBase.ReturnCode.Success
        @test sol_hq2.u[end][1] < 3

        # R24-H14: SellkeHybrid with StatePulse adding huge-infectivity agents preserves u_eff_exp
        rn_hp = @sellke_network begin
            @species I(t) [infectivity = Dirac(1e308)]
            β * I, S --> I
            ~ Dirac(2.0), I --> R
        end
        prob_hp = SellkeProblem(rn_hp, [:S => 5, :I => 2, :R => 0], (0.0, 2.0), [:β => 1e-306])
        ivs_hp = compile_interventions(InterventionProgram([pulse_pop(:I, 2; at = 0.5)]), Dict(:β => 1e-306))
        sol_hp = solve(prob_hp, SellkeHybrid(; interventions = ivs_hp); seed = 24)
        @test sol_hp.retcode == SciMLBase.ReturnCode.Success
        @test all(x -> all(>=(0), x), sol_hp.u)

        # R24-M1: CalendarTimeInversion does not snap subnormal crossing prematurely
        rn_sub = @sellke_network begin
            β * I, S --> I
            ~ Dirac(10.0), I --> R
        end
        prob_sub = SellkeProblem(rn_sub, [:S => 2, :I => 1, :R => 0], (0.0, 5.0), [:β => 1e-310])
        sol_cal = solve(prob_sub, SellkeHybrid(CalendarTimeInversion()); seed = 24)
        @test sol_cal.retcode == SciMLBase.ReturnCode.Success
        @test sol_cal.u[end][1] == 2
    end

    @testset "R24-H3, R24-H10, R24-H15: Continuous Network / MultiLayer / Households overflow & totals" begin
        rn_ml = @sellke_network begin
            @species S(t) [susceptibility = Dirac(1e-308)]
            @species I(t) [infectivity = Dirac(1e304)]
            β * I, S --> I
            ~ Dirac(10.0), I --> R
        end
        ml = MultiLayer(4, [(groups = [[1, 2], [3, 4]], β = 0.0, freq_dep = false)]; β_global = 1e4)
        prob_ml = SellkeProblem(rn_ml, [:S => 2, :I => 2, :R => 0], (0.0, 10.0), [:β => 1.0])
        sol_ml = solve(prob_ml, SellkeNetwork(ml); seed = 24)
        @test sol_ml.retcode == SciMLBase.ReturnCode.Success
        @test sol_ml.u[end][1] < 2

        hh = Households([2, 2]; β_global = 1e4, β_local = 1e4)
        sol_hh = solve(prob_ml, SellkeNetwork(hh); seed = 24)
        @test sol_hh.retcode == SciMLBase.ReturnCode.Success
        @test sol_hh.u[end][1] < 2
    end

    @testset "R24-H4, R24-H10, R24-H14, R24-H15, R24-L4: SellkeDiscrete well-mixed, network, & households" begin
        # R24-H14: Discrete :probability mode with scaled u_eff_exp
        rn_dp = @sellke_network begin
            @species I(t) [infectivity = Dirac(1e308)]
            β * I, S --> I
            ~ Dirac(2.0), I --> R
        end
        prob_dp = SellkeProblem(rn_dp, [:S => 4, :I => 2, :R => 0], (0.0, 3.0), [:β => 1e-307])
        sol_dp = solve(prob_dp, SellkeDiscrete(dt = 1.0, hazard_mode = :probability); seed = 24)
        @test sol_dp.retcode == SciMLBase.ReturnCode.Success
        @test sol_dp.u[end][1] < 4

        # R24-H4: Discrete well-mixed overflow susceptibility + re-entry + rebase
        rn_dsirs = @sellke_network begin
            @species S(t) [susceptibility = Dirac(1e-308)]
            @species I(t) [infectivity = Dirac(1e304)]
            β * I, S --> I
            ~ Dirac(10.0), I --> R
            ~ Dirac(1.0), R --> S
        end
        prob_ds = SellkeProblem(rn_dsirs, [:S => 4, :I => 2, :R => 0], (0.0, 15.0), [:β => 1e3])
        sol_ds = solve(prob_ds, SellkeDiscrete(dt = 1.0, rebase_interval = 1); seed = 24)
        @test sol_ds.retcode == SciMLBase.ReturnCode.Success
        @test minimum(u[1] for u in sol_ds.u) < 4

        # R24-H10 & R24-H15: Discrete MultiLayer network & Households with overflow susceptibility
        ml_d = MultiLayer(4, [(groups = [[1, 2], [3, 4]], β = 1e4, freq_dep = false)]; β_global = 1e4)
        prob_dn = SellkeProblem(rn_dsirs, [:S => 2, :I => 2, :R => 0], (0.0, 10.0), [:β => 1.0])
        sol_dn = solve(prob_dn, SellkeDiscrete(dt = 1.0, contact = ml_d); seed = 24)
        @test sol_dn.retcode == SciMLBase.ReturnCode.Success
        @test minimum(u[1] for u in sol_dn.u) < 2

        hh_d = Households([2, 2]; β_global = 1e4, β_local = 1e4)
        sol_dhh = solve(prob_dn, SellkeDiscrete(dt = 1.0, contact = hh_d); seed = 24)
        @test sol_dhh.retcode == SciMLBase.ReturnCode.Success
        @test minimum(u[1] for u in sol_dhh.u) < 2
    end
end
