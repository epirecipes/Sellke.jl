## Critical

None.

## High

- `src/solvers/final_size.jl:455` — `_extract_unit_beta_scale` certifies only reactions active at the first probe. An additional infection route proportional to `((β-1)*(β-2)*(β-3))^2` vanishes at all three probes. Alongside an ordinary `β`-linear route, it escapes both the symbolic check and the matrix comparisons, so `beta_interval` can certify a model whose infection pressure is nonlinear elsewhere. **Minimal fix:** inspect every structural reaction after substituting the other parameters. Skip only expressions identically zero with `β` still symbolic.
- `ext/SellkeReproductiveNumbersExt.jl:50` — Two competing exponential exits bypass the Catalyst rate comparison. An attached exponential passage can have a different mean from its Catalyst surrogate, and adding a second ordinary exponential exit makes the validator accept that mismatch. Both public reproduction-number methods then use `prob.system`, giving the wrong infectious lifetime or routing probabilities. **Minimal fix:** compare each accepted exponential exit’s inverse mean with the corresponding Catalyst per-capita rate. Retain the existing single-exit mean check for non-exponential dwells.
- `src/solvers/hybrid.jl:3039` — Discrete competing-risk carry conditions each losing clock on exceeding the **rounded** winning time. With `dt=1` and ceiling rounding, a winner at `2.2` and a loser at `2.4` are compatible with a recorded winning step of `3`. The carry code excludes that loser by conditioning on survival to `3`. Changing only the loser’s rate can therefore give the wrong post-intervention winner and exit time. The winner is also de-quantized using its marginal dwell law, omitting the other clocks’ survival factors. **Minimal fix:** retain the latent winning time when sampling the heap event and use it for both winner transport and loser conditioning. Keep the rounded time for scheduling.

## Medium

- `src/solvers/hybrid.jl:3002` — Markov `:exp_survival` draws always use ceiling quantization at `src/solvers/discrete.jl:247`, even with `dwell_rounding=:round`. Carry instead reconstructs a nearest-rounding bin and rounds the replacement dwell the same way. A rate-changing intervention therefore switches the Markov clock away from its geometric step law. **Minimal fix:** use ceiling bins and ceiling rescheduling for this Markov carry path regardless of `dwell_rounding`.
- `src/diagnostics.jl:414` — For `a > 400` and `q > 1e-250`, `_gamma_logq_ad` returns an affine expression with coefficients computed from stripped `Float64` primals. Nested forward AD therefore gives zero curvature with respect to Gamma shape for a censored sojourn, even though `log Q(a,z)` has nonzero shape curvature. This affects Hessians of `loglikelihood_sellke_path`. **Minimal fix:** use a differentiable evaluation for nested duals, or supply second derivatives for this branch. Verify with a censored Gamma dwell near `a=z=500`.
- `src/solvers/discrete.jl:184` — A valid small per-step exit probability can throw `InexactError`. For `p=1e-20` and an exponential draw near one, `ceil(Int, e / λ - 1e-12)` exceeds `typemax(Int)`, even for a simulation ending after two steps. **Minimal fix:** keep the rounded step count floating-point when constructing the `Float64` event time. Apply the same change to the multi-exit and intervention-carry geometric draws.

## Low

- `src/solvers/hybrid.jl:2871` — Branch carry computes age-conditioned weights using ordinary `ccdf`. When every survival probability underflows, line 2878 reverts to the entry probabilities. For equal-prior exponential branches with rates one and two at age 800, this assigns the faster branch probability one half, although its conditional probability is effectively zero. **Minimal fix:** normalize `log(branch_probability) + logccdf(d, age)` after subtracting the largest finite log weight.

## Performance

- `src/classify.jl:1160` — The L1.7 check searches all reaction metadata for a matching `PassageSpec` inside the outgoing-reaction loop. A model with many tagged passages can incur quadratic metadata work during classification while holding `_SYMBOLICS_LOCK`. **Minimal fix:** index passages by tag and source/destination pair once, then use the tag-first lookup already used by `compile_autonomous_exits`.

This was a read-only source review at `0d0cc96`. I did not run Julia tests, and the findings do not establish convergence across every requested interaction.