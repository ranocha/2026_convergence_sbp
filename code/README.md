# Numerical Experiments

This directory contains code to reproduce the numerical experiments described in the
manuscript: entropy-conservative (EC) summation-by-parts (SBP) flux-differencing
discretizations of periodic hyperbolic conservation laws converge to smooth solutions at
the operator order `p` in the discrete `M`-norm. Trixi.jl's per-variable `L2` error of the `DGMulti`
solver is the mass-matrix quadrature norm divided by the square root of the domain volume, so the
full-state error `(Σ_k L2_k^2)^{1/2}` reported for systems is the `M`-norm normalized by
`|Ω|^{1/2}` (for the scalar Burgers experiments on `[0, 1]`, `|Ω| = 1`). The experiments are
built with [Trixi.jl](https://github.com/trixi-framework/Trixi.jl) (`DGMulti` solver),
[SummationByPartsOperators.jl](https://github.com/ranocha/SummationByPartsOperators.jl), and
[TrixiShallowWater.jl](https://github.com/trixi-framework/TrixiShallowWater.jl).

This code is developed with Julia version 1.10 (1.10.11 and 1.10.14) on a MacBook Pro (Apple M
series). This directory carries its own project-local environment (`Project.toml` / `Manifest.toml`), which
`include("code.jl")` instantiates automatically.

To reproduce the results, start Julia in this directory and execute the following commands in
the Julia REPL. Start Julia with `--threads=auto` (i.e. `julia --threads=auto`) so that the
two-dimensional experiments make use of Trixi.jl's threaded right-hand side evaluations. The run
times stated below are for 12 threads on an Apple M-series machine with 16 cores.

```julia
julia> include("code.jl")

julia> entropy_conservation()             # each operator class is EC (machine-zero production)

julia> convergence_burgers_1d()           # Section 6.2; takes a few minutes

julia> convergence_euler_1d()             # Section 6.3; takes a few minutes

julia> convergence_shallow_water_2d()     # Section 6.4; about 50 minutes

julia> convergence_euler_2d()             # Section 6.5; about 20 minutes

julia> convergence_euler_2d_curved()      # Section 6.5; about 4 minutes

julia> positivity_euler_1d()              # Section 6.6, minimum density/pressure without limiting; a few minutes

julia> relative_entropy_diagnostics_euler_1d()  # Section 6.6, relative entropy and remainder ratio; < 1 minute

```

Alternatively, `run_all()` runs all of the above in sequence.

Each experiment prints its convergence tables and entropy-production values to the screen and
writes them to the `results` directory: the `results/*.tex` booktabs tables are `\input` by the
manuscript, and the `results/*.txt` logs record the full output. `convergence_euler_2d_curved()`
also emits `results/curved_mesh.tex`, a standalone TikZ picture of the curved periodic
mesh (no plotting package required), which the manuscript `\input`s like the tables.
`relative_entropy_diagnostics_euler_1d()` also writes the CairoMakie figure
`results/euler1d_relative_entropy.pdf`.

## Operator classes

All operators are diagonal-norm, fixed-local-stencil SBP operators (the theorem's class), with EC
flux differencing in the volume and an EC surface flux (no dissipation), on periodic domains:

- **FD-SBP**, two refinement modes: a single periodic block of orders 2/4/6 refined in the node
  count (`periodic_derivative_operator`); and multi-block SBP-SAT of interior orders 4/6 refined in
  the number of blocks (`derivative_operator(MattssonAlmquistVanDerWeide2018Accurate(), …)`), whose
  boundary-closure-limited global order is `p/2 + 1`.
- **DGSEM** (LGL nodal), degrees `k` — `DGMulti(approximation_type = SBP())`.
- **CGSEM** (continuous Galerkin spectral element), degrees `k` — `couple_continuously(...)`; a single
  periodic-block SBP operator with a non-uniform diagonal norm.
- **triangular (simplex) SBP** in 2D — `DGMulti(element_type = Tri(), approximation_type = SBP())`;
  a genuinely multidimensional, non-tensor-product SBP operator.

## Time integration

Time integration uses OrdinaryDiffEqLowStorageRK.jl (not the full OrdinaryDiffEq.jl), method
`RDPK3SpFSAL49` with error-based adaptive step-size control and strict `abstol = reltol = tol` so the
temporal error is far below the spatial error.
