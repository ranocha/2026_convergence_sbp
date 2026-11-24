# Install packages
import Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()

# Load packages
using Trixi
using TrixiShallowWater
using TrixiShallowWater: ShallowWaterEquations2D

using SummationByPartsOperators: periodic_derivative_operator, legendre_derivative_operator,
                                 couple_continuously, UniformPeriodicMesh1D,
                                 derivative_operator, MattssonAlmquistVanDerWeide2018Accurate,
                                 mass_matrix, grid

using OrdinaryDiffEqLowStorageRK: RDPK3SpFSAL49, ODEProblem, DiscreteCallback, terminate!,
                                  u_modified!, solve

using ForwardDiff: ForwardDiff
using LinearAlgebra: dot, Diagonal
using SparseArrays: sparse, nzrange, rowvals, nonzeros, droptol!

using CairoMakie: CairoMakie, Figure, Axis, Legend, LineElement, MarkerElement, scatterlines!,
                  save, set_theme!, theme_latexfonts, Cycle, @L_str
set_theme!(theme_latexfonts();
           fontsize = 26,
           linewidth = 3,
           markersize = 16,
           Lines = (cycle = Cycle([:color, :linestyle], covary = true),),
           Scatter = (cycle = Cycle([:color, :marker], covary = true),))

using Printf: @sprintf

# Generated LaTeX tables and text logs are written here; the manuscript `\input`s the
# `results/*.tex` tables directly.
const RESULTS = joinpath(@__DIR__, "results")
isdir(RESULTS) || mkdir(RESULTS)

# Threaded time integration: start Julia with `--threads=auto` to make use of it. This speeds up the
# two-dimensional experiments considerably (Trixi.jl threads the right-hand side evaluations).
const DEFAULT_ALG = RDPK3SpFSAL49(thread = Trixi.Threaded())


#####################################################################
# Convergence driver
#
# All experiments discretize periodic hyperbolic conservation laws with entropy-conservative (EC)
# summation-by-parts (SBP) flux differencing (EC volume flux = EC surface flux, no dissipation) and
# measure the discrete `L2` error against a smooth reference solution. Trixi's discrete `L2` error of
# component `k` is `(Σ_i m_i e_{i,k}^2 / Σ_i m_i)^{1/2}` with the SBP/DG mass-matrix quadrature
# weights `m_i` (`md.wJq`), i.e. the `M`-norm of the theorem normalized by `|Ω|^{1/2}`, where
# `|Ω| = Σ_i m_i` is the discrete domain volume. For systems, the tables report the full-state error
# `(Σ_k L2_k^2)^{1/2} = ‖u_h − u_I‖_M / |Ω|^{1/2}`, so the EOC columns verify
# `‖u_h − u_I‖_M = O(h^p)`.

"One refinement level's result: mesh size `h`, node/element count `n`, per-variable L2 errors, EOCs."
struct EOCRow
    h::Float64
    n::Int
    l2::Vector{Float64}
    eoc::Vector{Float64}   # same length as l2; NaN in the first row
end

"""
    solve_semi(semi, tspan; tol, alg)

Integrate a Trixi.jl semidiscretization in time with error-based adaptive step-size control
(`RDPK3SpFSAL49`, `abstol = reltol = tol`), returning the ODE solution. Strict tolerances keep the
temporal error well below the spatial error so the reported L2 error is the spatial error.
"""
function solve_semi(semi, tspan; tol = 1e-11, alg = DEFAULT_ALG)
    ode = semidiscretize(semi, tspan)
    sol = solve(ode, alg; abstol = tol, reltol = tol,
                save_everystep = false, maxiters = 10^8)
    return sol
end

"""
    l2_error(semi, sol)

Per-component discrete L2 errors of the final state against the analytic solution stored in `semi`.
Uses Trixi.jl's `AnalysisCallback`, whose L2 norm is the mass-matrix quadrature norm normalized by
`|Ω|^{1/2}`.
"""
function l2_error(semi, sol)
    ac = AnalysisCallback(semi; analysis_errors = [:l2_error])
    res = ac(sol)              # NamedTuple with fields :l2 and :linf
    return collect(res.l2)
end

"""
    entropy_production(semi; t = 0.0, u_ode = nothing)

Semidiscrete entropy production ∫ w·(du/dt) evaluated directly from the RHS at time `t`
(default: the initial condition). For an entropy-conservative scheme on a periodic domain this is
machine zero (verifies the discrete entropy conservation lemma).
"""
function entropy_production(semi; t = 0.0, u_ode = nothing)
    u0 = u_ode === nothing ? compute_coefficients(t, semi) : u_ode
    du = similar(u0)
    Trixi.rhs!(du, u0, semi, t)
    mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
    u = Trixi.wrap_array(u0, semi)
    duw = Trixi.wrap_array(du, semi)
    return Trixi.analyze(Trixi.entropy_timederivative, duw, u, t, mesh, equations, solver, cache)
end

"""
    run_eoc(build_semi, levels; tspan, tol, alg)

For each refinement level `lvl in levels`, call `build_semi(lvl) -> (semi, h, n)`, solve in time,
and record the per-variable L2 error and the experimental order of convergence (EOC).
Returns a `Vector{EOCRow}`.
"""
function run_eoc(build_semi, levels; tspan, tol = 1e-11, alg = DEFAULT_ALG)
    rows = EOCRow[]
    for (k, lvl) in enumerate(levels)
        semi, h, n = build_semi(lvl)
        sol = solve_semi(semi, tspan; tol = tol, alg = alg)
        l2 = l2_error(semi, sol)
        eoc = fill(NaN, length(l2))
        if k > 1
            prev = rows[end]
            @. eoc = log(prev.l2 / l2) / log(prev.h / h)
        end
        push!(rows, EOCRow(h, n, l2, eoc))
    end
    return rows
end

"""
    dt_independence(build_semi, level, tols; tspan, alg)

Solve the same spatial discretization (`build_semi(level)`) at several time tolerances and return the
per-tolerance L2 errors. Tolerance-independent errors (to printed digits) confirm the reported error
is the spatial error, not temporal.
"""
function dt_independence(build_semi, level, tols; tspan, alg = DEFAULT_ALG)
    out = Tuple{Float64, Vector{Float64}}[]
    for tol in tols
        semi, _, _ = build_semi(level)
        sol = solve_semi(semi, tspan; tol = tol, alg = alg)
        push!(out, (tol, l2_error(semi, sol)))
    end
    return out
end

"""
    fullstate_error(r::EOCRow; vars = Colon())

Full-state error `(Σ_k L2_k^2)^{1/2}` over the components `vars` of one refinement level, i.e.
`‖u_h − u_I‖_M / |Ω|^{1/2}`.
"""
fullstate_error(r::EOCRow; vars = Colon()) = sqrt(sum(abs2, r.l2[vars]))

"""
    fullstate(rows; vars = Colon())

Single-column rows for a merged multi-column table: the full-state error over the components `vars`
(see `fullstate_error`) and the EOC of that quantity.
"""
function fullstate(rows::Vector{EOCRow}; vars = Colon())
    out = EOCRow[]
    for (k, r) in enumerate(rows)
        err = fullstate_error(r; vars)
        eoc = k == 1 ? NaN : log(out[end].l2[1] / err) / log(out[end].h / r.h)
        push!(out, EOCRow(r.h, r.n, [err], [eoc]))
    end
    return out
end


#####################################################################
# LaTeX / text output

"""
    latex_table(rows; caption, label, varnames, countname)

Render a booktabs convergence table. Columns: h, the refinement count (`countname`, i.e. `N_e`
elements/blocks or `N_n` nodes per coordinate direction), then for each variable an L2-error column
and an EOC column. Returns the LaTeX string.
"""
function latex_table(rows::Vector{EOCRow}; caption, label, varnames = ["u"],
                     countname = "N_e")
    nv = length(varnames)
    io = IOBuffer()
    colspec = "cc" * repeat("cc", nv)
    println(io, "\\begin{table}[!htb]")
    println(io, "  \\centering")
    println(io, "  \\caption{", caption, "}")
    println(io, "  \\label{", label, "}")
    println(io, "  \\begin{tabular}{", colspec, "}")
    println(io, "    \\toprule")
    header = "\$h\$ & \$$(countname)\$"
    for v in varnames
        header *= " & \\multicolumn{2}{c}{\$$(v)\$}"
    end
    println(io, "    ", header, " \\\\")
    # sub-header with L2 / EOC
    sub = " & "
    for _ in 1:nv
        sub *= " & \$L^2\$ & EOC"
    end
    println(io, "    ", sub, " \\\\")
    println(io, "    \\midrule")
    for row in rows
        line = @sprintf("    %.3e & %d", row.h, row.n)
        for j in 1:nv
            line *= @sprintf(" & %.3e & ", row.l2[j])
            line *= isnan(row.eoc[j]) ? "---" : @sprintf("%.2f", row.eoc[j])
        end
        line *= " \\\\"
        println(io, line)
    end
    println(io, "    \\bottomrule")
    println(io, "  \\end{tabular}")
    println(io, "\\end{table}")
    return String(take!(io))
end

"""
    merge_rows(rows_list)

Combine several `Vector{EOCRow}` that share the same `h`/`n` refinement levels (e.g. one per operator
order or degree) into a single `Vector{EOCRow}` whose `l2`/`eoc` vectors are the concatenation
across configurations — for multi-column convergence tables.
"""
function merge_rows(rows_list::Vector{Vector{EOCRow}})
    nlev = length(first(rows_list))
    merged = EOCRow[]
    for i in 1:nlev
        h = first(rows_list)[i].h
        n = first(rows_list)[i].n
        l2 = reduce(vcat, [rs[i].l2 for rs in rows_list])
        eoc = reduce(vcat, [rs[i].eoc for rs in rows_list])
        push!(merged, EOCRow(h, n, l2, eoc))
    end
    return merged
end

"""
Plain-text convergence table for logs. With `fullstate_vars` (e.g. `Colon()` or `1:3`), a last
column reports the full-state error over these components and its EOC (see `fullstate`).
"""
function text_table(rows::Vector{EOCRow}; title = "", varnames = ["u"], production = NaN,
                    countname = "N_e", fullstate_vars = nothing)
    io = IOBuffer()
    isempty(title) || println(io, title)
    nv = length(varnames)
    full = fullstate_vars === nothing ? nothing : fullstate(rows; vars = fullstate_vars)
    header = @sprintf("%-12s %6s", "h", countname)
    for v in varnames
        header *= @sprintf(" | %-12s %6s", "L2[$v]", "EOC")
    end
    full === nothing || (header *= @sprintf(" | %-12s %6s", "L2[full]", "EOC"))
    println(io, header)
    for (k, row) in enumerate(rows)
        line = @sprintf("%-12.4e %6d", row.h, row.n)
        for j in 1:nv
            eoc = isnan(row.eoc[j]) ? "  ---" : @sprintf("%5.2f", row.eoc[j])
            line *= @sprintf(" | %-12.4e %6s", row.l2[j], eoc)
        end
        if full !== nothing
            eoc = isnan(full[k].eoc[1]) ? "  ---" : @sprintf("%5.2f", full[k].eoc[1])
            line *= @sprintf(" | %-12.4e %6s", full[k].l2[1], eoc)
        end
        println(io, line)
    end
    isnan(production) || println(io, @sprintf("entropy production (finest, from RHS at t0): %.3e", production))
    return String(take!(io))
end


#####################################################################
# Operator-class builders (return `(semi, h, n)` for `run_eoc`)
#
# All builders produce diagonal-norm, fixed-local-stencil SBP operators (the theorem's class) with EC
# flux differencing in the volume and an EC `surface_flux` (no dissipation), on a periodic domain.
# `h` is the mesh size (domain length / count) and `n` the count per dimension (nodes for FD-SBP,
# elements for DGSEM / triangular), used for the EOC and the tables.

_tuple(x, ndims) = ntuple(_ -> x, ndims)

"""
    build_fdsbp(equations, ic; flux, accuracy_order, N, xmin, xmax, ndims, source_terms)

Periodic FD-SBP operator of `accuracy_order` on `N` nodes per dimension (single periodic block).
Refine by increasing `N`.
"""
function build_fdsbp(equations, ic; flux, accuracy_order, N, xmin, xmax,
                     ndims = 1, source_terms = nothing)
    D = periodic_derivative_operator(derivative_order = 1, accuracy_order = accuracy_order,
                                     xmin = xmin, xmax = xmax, N = N)
    elem = ndims == 1 ? Line() : Quad()
    solver = DGMulti(element_type = elem, approximation_type = D,
                     surface_flux = flux,
                     volume_integral = VolumeIntegralFluxDifferencing(flux))
    mesh = DGMultiMesh(solver, coordinates_min = _tuple(xmin, ndims),
                       coordinates_max = _tuple(xmax, ndims))
    semi = SemidiscretizationHyperbolic(mesh, equations, ic, solver;
                                        source_terms = source_terms,
                                        boundary_conditions = boundary_condition_periodic)
    return semi, (xmax - xmin) / N, N
end

"""
    build_fdsbp_multiblock(equations, ic; flux, accuracy_order, nodes_per_block, cells, xmin, xmax,
                           ndims, source_terms)

Multi-block finite-difference SBP: a non-periodic diagonal-norm SBP operator of interior order
`accuracy_order` (the boundary-optimized family of Mattsson, Almquist & van der Weide, 2018) with
`nodes_per_block` nodes per element, on `cells` blocks per dimension coupled through the EC surface
flux (SBP-SAT). This is the DG-style *h*-refinement mode of FD-SBP: refine the number of blocks at
fixed nodes per block (as opposed to `build_fdsbp`, which refines the node count of a single periodic
block). The assembled operator's pointwise accuracy is limited by the closures to `accuracy_order/2`;
the classical linear theory adds one order, so the expected rate is `accuracy_order/2 + 1`.
"""
function build_fdsbp_multiblock(equations, ic; flux, accuracy_order, nodes_per_block, cells,
                                xmin, xmax, ndims = 1, source_terms = nothing)
    D = derivative_operator(MattssonAlmquistVanDerWeide2018Accurate();
                            derivative_order = 1, accuracy_order = accuracy_order,
                            xmin = 0.0, xmax = 1.0, N = nodes_per_block)
    elem = ndims == 1 ? Line() : Quad()
    solver = DGMulti(element_type = elem, approximation_type = D,
                     surface_flux = flux,
                     volume_integral = VolumeIntegralFluxDifferencing(flux))
    mesh = DGMultiMesh(solver, _tuple(cells, ndims);
                       coordinates_min = _tuple(xmin, ndims),
                       coordinates_max = _tuple(xmax, ndims), periodicity = true)
    semi = SemidiscretizationHyperbolic(mesh, equations, ic, solver;
                                        source_terms = source_terms,
                                        boundary_conditions = boundary_condition_periodic)
    return semi, (xmax - xmin) / cells, cells
end

"""
    build_cgsem(equations, ic; flux, polydeg, cells, xmin, xmax, ndims, source_terms)

Continuous-Galerkin spectral-element (CGSEM) operator of degree `polydeg` on `cells` periodic elements
per dimension, assembled from a Legendre--Gauss--Lobatto element operator by continuous coupling
(`couple_continuously`) into a single periodic block SBP operator with a non-uniform diagonal norm.
Refine by increasing `cells`.
"""
function build_cgsem(equations, ic; flux, polydeg, cells, xmin, xmax,
                     ndims = 1, source_terms = nothing)
    D = couple_continuously(legendre_derivative_operator(xmin = 0.0, xmax = 1.0, N = polydeg + 1),
                            UniformPeriodicMesh1D(xmin = xmin, xmax = xmax, Nx = cells))
    elem = ndims == 1 ? Line() : Quad()
    solver = DGMulti(element_type = elem, approximation_type = D,
                     surface_flux = flux,
                     volume_integral = VolumeIntegralFluxDifferencing(flux))
    mesh = DGMultiMesh(solver, coordinates_min = _tuple(xmin, ndims),
                       coordinates_max = _tuple(xmax, ndims))
    semi = SemidiscretizationHyperbolic(mesh, equations, ic, solver;
                                        source_terms = source_terms,
                                        boundary_conditions = boundary_condition_periodic)
    return semi, (xmax - xmin) / cells, cells
end

"""
    build_dgsem(equations, ic; flux, polydeg, cells, xmin, xmax, ndims, source_terms)

Nodal DGSEM (LGL, `approximation_type = SBP()`) of degree `polydeg` on `cells` elements per
dimension (`Line`/`Quad`). Refine by increasing `cells`.
"""
function build_dgsem(equations, ic; flux, polydeg, cells, xmin, xmax,
                     ndims = 1, source_terms = nothing)
    elem = ndims == 1 ? Line() : Quad()
    solver = DGMulti(polydeg = polydeg, element_type = elem, approximation_type = SBP(),
                     surface_flux = flux,
                     volume_integral = VolumeIntegralFluxDifferencing(flux))
    mesh = DGMultiMesh(solver, _tuple(cells, ndims);
                       coordinates_min = _tuple(xmin, ndims),
                       coordinates_max = _tuple(xmax, ndims), periodicity = true)
    semi = SemidiscretizationHyperbolic(mesh, equations, ic, solver;
                                        source_terms = source_terms,
                                        boundary_conditions = boundary_condition_periodic)
    return semi, (xmax - xmin) / cells, cells
end

"""
    build_tri(equations, ic; flux, polydeg, cells, xmin, xmax, source_terms)

Triangular (simplex) SBP of degree `polydeg` on a `cells × cells` periodic 2D mesh — a genuinely
multidimensional, non-tensor-product diagonal-norm SBP operator with an EC (non-dissipative)
`surface_flux`. Refine by increasing `cells`.

Sources of these operators: the general multidimensional/simplex SBP theory of Hicken, Del Rey
Fernández & Zingg (2016, doi:10.1137/15M1038360); diagonal-E operators from quadrature rules with
nodes on the element boundary as in Chen & Shu (2017, doi:10.1016/j.jcp.2017.05.025). StartUpDG's
`RefElemData(Tri(), SBP(), N)` defaults to `SBP{Kubatko{LobattoFaceNodes}}`, i.e. Kubatko's degree
`2N-1` rules with `N+2` Gauss-Lobatto nodes per face, assembled from hybridized SBP operators as in
Section 3.2 of Wu, Kubatko & Chan (2021, doi:10.1016/j.camwa.2020.11.006).
"""
function build_tri(equations, ic; flux, polydeg, cells, xmin, xmax, source_terms = nothing)
    solver = DGMulti(polydeg = polydeg, element_type = Tri(), approximation_type = SBP(),
                     surface_flux = flux,
                     volume_integral = VolumeIntegralFluxDifferencing(flux))
    mesh = DGMultiMesh(solver, (cells, cells); coordinates_min = (xmin, xmin),
                       coordinates_max = (xmax, xmax), periodicity = true)
    semi = SemidiscretizationHyperbolic(mesh, equations, ic, solver;
                                        source_terms = source_terms,
                                        boundary_conditions = boundary_condition_periodic)
    return semi, (xmax - xmin) / cells, cells
end


#####################################################################
# Entropy conservation of the operator classes

"""
    entropy_conservation()

Build EC flux-differencing semidiscretizations for the operator classes used in the paper and verify
that each is entropy conservative: the semidiscrete entropy production evaluated from the RHS is
machine zero. Classes: (i) periodic FD-SBP, (i') multi-block FD-SBP, (ii) DGSEM (LGL), (iii) CGSEM
(continuous Galerkin), (iv) triangular (simplex) SBP in 2D.
"""
function entropy_conservation()
    eq1 = LinearScalarAdvectionEquation1D(1.0)
    eq2 = LinearScalarAdvectionEquation2D(1.0, 1.0)
    ic1(x, t, e) = SVector(sinpi(x[1]))
    ic2(x, t, e) = SVector(sinpi(x[1]) * sinpi(x[2]))

    report(name, semi) = println(rpad(name, 34), " entropy production = ", entropy_production(semi))

    # (i) FD-SBP periodic, order 4, N = 32, 1D
    let
        D = periodic_derivative_operator(derivative_order = 1, accuracy_order = 4,
                                         xmin = -1.0, xmax = 1.0, N = 32)
        solver = DGMulti(element_type = Line(), approximation_type = D,
                         surface_flux = flux_central,
                         volume_integral = VolumeIntegralFluxDifferencing(flux_central))
        mesh = DGMultiMesh(solver, coordinates_min = (-1.0,), coordinates_max = (1.0,))
        semi = SemidiscretizationHyperbolic(mesh, eq1, ic1, solver,
                                            boundary_conditions = boundary_condition_periodic)
        report("(i) FD-SBP order 4 Line", semi)
    end

    # (i') FD-SBP multi-block, interior order 4, 11 nodes/block on 8 blocks, 1D
    let
        D = derivative_operator(MattssonAlmquistVanDerWeide2018Accurate(); derivative_order = 1,
                                accuracy_order = 4, xmin = 0.0, xmax = 1.0, N = 11)
        solver = DGMulti(element_type = Line(), approximation_type = D,
                         surface_flux = flux_central,
                         volume_integral = VolumeIntegralFluxDifferencing(flux_central))
        mesh = DGMultiMesh(solver, (8,); coordinates_min = (-1.0,), coordinates_max = (1.0,),
                           periodicity = true)
        semi = SemidiscretizationHyperbolic(mesh, eq1, ic1, solver,
                                            boundary_conditions = boundary_condition_periodic)
        report("(i') FD-SBP multi-block Line", semi)
    end

    # (ii) DGSEM, degree 3, 8 elements, 1D
    let
        solver = DGMulti(polydeg = 3, element_type = Line(), approximation_type = SBP(),
                         surface_flux = flux_central,
                         volume_integral = VolumeIntegralFluxDifferencing(flux_central))
        mesh = DGMultiMesh(solver, (8,); coordinates_min = (-1.0,), coordinates_max = (1.0,),
                           periodicity = true)
        semi = SemidiscretizationHyperbolic(mesh, eq1, ic1, solver,
                                            boundary_conditions = boundary_condition_periodic)
        report("(ii) DGSEM k=3 Line", semi)
    end

    # (iii) CGSEM, degree 3 (N=4 nodes) on 8 periodic elements, 1D — continuous coupling (non-uniform norm)
    let
        D = couple_continuously(legendre_derivative_operator(xmin = 0.0, xmax = 1.0, N = 4),
                                UniformPeriodicMesh1D(xmin = -1.0, xmax = 1.0, Nx = 8))
        solver = DGMulti(element_type = Line(), approximation_type = D,
                         surface_flux = flux_central,
                         volume_integral = VolumeIntegralFluxDifferencing(flux_central))
        mesh = DGMultiMesh(solver, coordinates_min = (-1.0,), coordinates_max = (1.0,))
        semi = SemidiscretizationHyperbolic(mesh, eq1, ic1, solver,
                                            boundary_conditions = boundary_condition_periodic)
        report("(iii) CGSEM k=3 Line", semi)
    end

    # (iv) triangular (simplex) SBP, degree 3, 2D — EC (non-dissipative) surface flux
    let
        solver = DGMulti(polydeg = 3, element_type = Tri(), approximation_type = SBP(),
                         surface_flux = flux_central,
                         volume_integral = VolumeIntegralFluxDifferencing(flux_central))
        mesh = DGMultiMesh(solver, (8, 8); coordinates_min = (-1.0, -1.0),
                           coordinates_max = (1.0, 1.0), periodicity = true)
        semi = SemidiscretizationHyperbolic(mesh, eq2, ic2, solver,
                                            boundary_conditions = boundary_condition_periodic)
        report("(iv) Tri() SBP k=3 2D", semi)
    end

    return nothing
end


#####################################################################
# Burgers, 1D (Section 6.2)

"""
    convergence_burgers_1d()

Scalar Burgers convergence sweep over all operator classes. Entropy-conservative flux differencing
with the quadratic entropy on a periodic domain, manufactured smooth solution `u = 2 + sin(2π(x−t))`
on `[0,1]`, `T = 0.5`. Reports the L2 (= M-norm, since `|Ω| = 1`) EOC tables and the semidiscrete entropy production
(≈ 0 = EC). Writes `results/burgers1d*.tex` and `results/burgers1d.txt`.
"""
function convergence_burgers_1d()
    equations = InviscidBurgersEquation1D()
    ic  = initial_condition_convergence_test
    src = source_terms_convergence_test
    flux = flux_ec                  # EC two-point flux; native normal-vector interface
    xmin, xmax = 0.0, 1.0
    tspan = (0.0, 0.5)
    tol = 1e-13                     # tight enough that even the order-6 errors at N = 256 are spatial
    degrees = (1, 2, 3, 4)          # polynomial degrees of the element-based operators

    io = IOBuffer()
    println(io, "Burgers 1D, EC flux differencing, manufactured u=2+sin(2π(x−t)), T=0.5.\n")

    # ---- FD-SBP orders 2/4/6, refine N ----
    Ns = (32, 64, 128, 256)
    fd_rows = Vector{EOCRow}[]
    for p in (2, 4, 6)
        build(N) = build_fdsbp(equations, ic; flux = flux, accuracy_order = p,
                               N = N, xmin = xmin, xmax = xmax, source_terms = src)
        rows = run_eoc(build, Ns; tspan = tspan, tol = tol)
        prod = entropy_production(build(Ns[2])[1])
        push!(fd_rows, rows)
        println(io, text_table(rows; title = "FD-SBP order $p (refine N_n):", countname = "N_n",
                               varnames = ["u"], production = prod))
        println(io)
    end
    fd_merged = merge_rows(fd_rows)
    fd_tex = latex_table(fd_merged;
        caption = "Burgers 1D, EC flux differencing, single periodic FD-SBP block of orders 2, 4, 6, " *
                  "refined in the node count. \$L^2\$ (\$M\$-norm) error and experimental order of " *
                  "convergence (EOC).",
        label = "tab:burgers-fdsbp", countname = "N_n",
        varnames = ["\\text{order 2}", "\\text{order 4}", "\\text{order 6}"])

    # ---- Multi-block FD-SBP (Mattsson-Almquist-van der Weide 2018), refine the block count ----
    mb_rows = Vector{EOCRow}[]
    for (p, Nn) in ((4, 11), (6, 15))
        build(nb) = build_fdsbp_multiblock(equations, ic; flux = flux, accuracy_order = p,
                                           nodes_per_block = Nn, cells = nb,
                                           xmin = xmin, xmax = xmax, source_terms = src)
        rows = run_eoc(build, (8, 16, 32, 64); tspan = tspan, tol = tol)
        prod = entropy_production(build(16)[1])
        push!(mb_rows, rows)
        println(io, text_table(rows; title = "FD-SBP multi-block, interior order $p ($Nn nodes/block, refine blocks):",
                               varnames = ["u"], production = prod))
        println(io)
    end
    mb_tex = latex_table(merge_rows(mb_rows);
        caption = "Burgers 1D, EC flux differencing, multi-block FD-SBP operators of interior " *
                  "orders 4 and 6, refined in the number of blocks at fixed nodes per block " *
                  "(\$L^2\$ error and EOC).",
        label = "tab:burgers-fdsbp-multiblock",
        varnames = ["\\text{interior order 4}", "\\text{interior order 6}"])

    # ---- DGSEM k=1/2/3/4, refine cells ----
    cells = (8, 16, 32, 64)
    dg_rows = Vector{EOCRow}[]
    for k in degrees
        build(nc) = build_dgsem(equations, ic; flux = flux, polydeg = k,
                                cells = nc, xmin = xmin, xmax = xmax, source_terms = src)
        rows = run_eoc(build, cells; tspan = tspan, tol = tol)
        prod = entropy_production(build(cells[2])[1])
        push!(dg_rows, rows)
        println(io, text_table(rows; title = "DGSEM k=$k (refine cells):",
                               varnames = ["u"], production = prod))
        println(io)
    end
    dg_merged = merge_rows(dg_rows)
    dg_tex = latex_table(dg_merged;
        caption = "Burgers 1D, EC flux differencing, DGSEM of degrees \$k = 1, 2, 3, 4\$ " *
                  "(\$L^2\$ error and EOC).",
        label = "tab:burgers-dgsem",
        varnames = ["k=$k" for k in degrees])

    # ---- CGSEM (continuous Galerkin, couple_continuously) k=1/2/3/4, refine element count ----
    cg_rows = Vector{EOCRow}[]
    for k in degrees
        build(nc) = build_cgsem(equations, ic; flux = flux, polydeg = k,
                                cells = nc, xmin = xmin, xmax = xmax, source_terms = src)
        rows = run_eoc(build, cells; tspan = tspan, tol = tol)
        prod = entropy_production(build(cells[2])[1])
        push!(cg_rows, rows)
        println(io, text_table(rows; title = "CGSEM k=$k (refine elements):",
                               varnames = ["u"], production = prod))
        println(io)
    end
    cg_tex = latex_table(merge_rows(cg_rows);
        caption = "Burgers 1D, EC flux differencing, CGSEM operators of degrees \$k = 1, 2, 3, 4\$ " *
                  "(\$L^2\$ error and EOC).",
        label = "tab:burgers-cgsem",
        varnames = ["k=$k" for k in degrees])

    write(joinpath(RESULTS, "burgers1d.txt"), String(take!(io)))
    write(joinpath(RESULTS, "burgers1d_fdsbp.tex"), fd_tex)
    write(joinpath(RESULTS, "burgers1d_fdsbp_multiblock.tex"), mb_tex)
    write(joinpath(RESULTS, "burgers1d_cgsem.tex"), cg_tex)
    write(joinpath(RESULTS, "burgers1d_dgsem.tex"), dg_tex)
    print(read(joinpath(RESULTS, "burgers1d.txt"), String))
    println("convergence_burgers_1d done")
    return nothing
end


#####################################################################
# Compressible Euler, 1D (Section 6.3)

# Smooth contact wave ρ = 1 + 0.2 sin(2π(x − v₁t)), v₁ = 0.1, p = 20 constant — an exact solution of
# the Euler equations.
function euler1d_density_wave(x, t, eq)
    v1 = 0.1
    rho = 1 + 0.2 * sinpi(2 * (x[1] - v1 * t))
    p = 20.0
    return prim2cons(SVector(rho, v1, p), eq)
end

"""
    convergence_euler_1d()

Compressible Euler in 1D, EC flux differencing with `flux_ranocha`. Two exact smooth tests on a
periodic domain (EC flux differencing + EC surface flux, no dissipation):
(A) density wave `ρ = 1 + 0.2 sin(2π(x − 0.1 t))`, `v = 0.1`, `p = 20` (exact, source-free);
(B) manufactured convergence test (all variables non-constant, exact with a state-independent source).
Reports the full-state L2 error (`M`-norm normalized by `|Ω|^{1/2}`) with its EOC and the
semidiscrete entropy production (≈ 0 = EC).
Writes `results/euler1d*.tex` and `results/euler1d.txt`.
"""
function convergence_euler_1d()
    equations = CompressibleEulerEquations1D(1.4)

    io = IOBuffer()
    println(io, "Euler 1D, EC flux differencing (flux_ranocha).\n")

    # ================= (A) density wave (exact, source-free) =================
    ic = euler1d_density_wave
    xmin, xmax = -1.0, 1.0
    tspan = (0.0, 1.0)
    Ns = (16, 32, 64, 128)          # kept below the ~1e-10 roundoff/temporal floor for order 6
    cells = (8, 16, 32, 64)
    degrees = (1, 2, 3, 4)          # polynomial degrees of the element-based operators
    println(io, "=== (A) density wave, T=1 (exact, source-free) ===\n")

    # FD-SBP orders 2/4/6
    fd = Vector{EOCRow}[]
    for p in (2, 4, 6)
        build(N) = build_fdsbp(equations, ic; flux = flux_ranocha, accuracy_order = p,
                               N = N, xmin = xmin, xmax = xmax)
        rows = run_eoc(build, Ns; tspan = tspan, tol = 1e-13)
        prod = entropy_production(build(Ns[2])[1])
        push!(fd, fullstate(rows))
        println(io, text_table(rows; title = "FD-SBP order $p (density,ρv,E):", countname = "N_n",
                               varnames = ["rho", "rhov", "E"], production = prod,
                               fullstate_vars = Colon()))
        println(io)
    end
    write(joinpath(RESULTS, "euler1d_dw_fdsbp.tex"),
          latex_table(merge_rows(fd);
            caption = "Euler 1D density wave, EC flux differencing, periodic " *
                      "FD-SBP orders 2, 4, 6 (full-state \$L^2\$ error and EOC).",
            label = "tab:euler1d-dw-fdsbp", countname = "N_n",
            varnames = ["\\text{order 2}", "\\text{order 4}", "\\text{order 6}"]))

    # Multi-block FD-SBP (Mattsson-Almquist-van der Weide 2018), refine the block count, flux_ranocha
    mb = Vector{EOCRow}[]
    for (p, Nn) in ((4, 11), (6, 15))
        build(nb) = build_fdsbp_multiblock(equations, ic; flux = flux_ranocha, accuracy_order = p,
                                           nodes_per_block = Nn, cells = nb, xmin = xmin, xmax = xmax)
        rows = run_eoc(build, (4, 8, 16, 32); tspan = tspan, tol = 1e-13)
        prod = entropy_production(build(8)[1])
        push!(mb, fullstate(rows))
        println(io, text_table(rows; title = "FD-SBP multi-block interior order $p ($Nn nodes/block) (density,ρv,E):",
                               varnames = ["rho", "rhov", "E"], production = prod,
                               fullstate_vars = Colon()))
        println(io)
    end
    write(joinpath(RESULTS, "euler1d_dw_fdsbp_multiblock.tex"),
          latex_table(merge_rows(mb);
            caption = "Euler 1D density wave, EC flux differencing, " *
                      "multi-block FD-SBP operators of interior orders 4 and 6, refined in the " *
                      "number of blocks (full-state \$L^2\$ error and EOC).",
            label = "tab:euler1d-dw-fdsbp-multiblock",
            varnames = ["\\text{interior order 4}", "\\text{interior order 6}"]))

    # CGSEM k=1,2,3,4 (continuous-Galerkin member of the element-based class)
    cg = Vector{EOCRow}[]
    for k in degrees
        build(nc) = build_cgsem(equations, ic; flux = flux_ranocha, polydeg = k,
                                cells = nc, xmin = xmin, xmax = xmax)
        rows = run_eoc(build, cells; tspan = tspan, tol = 1e-13)
        prod = entropy_production(build(cells[2])[1])
        push!(cg, fullstate(rows))
        println(io, text_table(rows; title = "CGSEM k=$k (density,ρv,E):",
                               varnames = ["rho", "rhov", "E"], production = prod,
                               fullstate_vars = Colon()))
        println(io)
    end
    write(joinpath(RESULTS, "euler1d_dw_cgsem.tex"),
          latex_table(merge_rows(cg);
            caption = "Euler 1D density wave, EC flux differencing, " *
                      "CGSEM operators of degrees \$k = 1, 2, 3, 4\$ " *
                      "(full-state \$L^2\$ error and EOC).",
            label = "tab:euler1d-dw-cgsem",
            varnames = ["k=$k" for k in degrees]))

    # ================= (B) manufactured nonlinear cross-check =================
    icm = initial_condition_convergence_test
    srcm = source_terms_convergence_test
    println(io, "\n=== (B) manufactured convergence test, T=0.5 (nonlinear, exact with source) ===\n")
    nl = Vector{EOCRow}[]
    for p in (2, 4, 6)
        build(N) = build_fdsbp(equations, icm; flux = flux_ranocha, accuracy_order = p,
                               N = N, xmin = 0.0, xmax = 2.0, source_terms = srcm)
        rows = run_eoc(build, Ns; tspan = (0.0, 0.5), tol = 1e-14)
        prod = entropy_production(build_fdsbp(equations, icm; flux = flux_ranocha, accuracy_order = p,
                                              N = 64, xmin = 0.0, xmax = 2.0)[1])
        push!(nl, fullstate(rows))
        println(io, text_table(rows; title = "FD-SBP order $p, manufactured (density,ρv,E):",
                               countname = "N_n",
                               varnames = ["rho", "rhov", "E"], production = prod,
                               fullstate_vars = Colon()))
        println(io)
    end
    write(joinpath(RESULTS, "euler1d_manufactured.tex"),
          latex_table(merge_rows(nl);
            caption = "Euler 1D manufactured solution (nonlinear), EC flux differencing, periodic " *
                      "FD-SBP orders 2, 4, 6 (full-state \$L^2\$ error and EOC).",
            label = "tab:euler1d-manufactured", countname = "N_n",
            varnames = ["\\text{order 2}", "\\text{order 4}", "\\text{order 6}"]))

    write(joinpath(RESULTS, "euler1d.txt"), String(take!(io)))
    print(read(joinpath(RESULTS, "euler1d.txt"), String))
    println("convergence_euler_1d done")
    return nothing
end


#####################################################################
# Shallow water, 2D (Section 6.4)

# Genuinely 2D manufactured flat-bottom solution with a state-independent source:
#   h = H₀ + A sin(2π(x − u₀t)) + B sin(2π(y − v₀t)), (u,v) = (u₀,v₀),
#   S = (0, g h ∂ₓh, g h ∂_yh, 0).
"""
    convergence_shallow_water_2d()

Shallow water (TrixiShallowWater) with flat bathymetry (`b ≡ 0`) in 2D. For a flat bottom the
nonconservative topography term vanishes and `flux_wintermeyer_etal` reduces to the full conservative
SW flux, giving a purely entropy-conservative flux-differencing scheme — matching the analysis
(state-independent sources only). Genuinely 2D manufactured solution, `T = 0.25`, on `Quad` and `Tri`
elements. Reports the full-state L2 error of `(h, hu, hv)` (`M`-norm normalized by `|Ω|^{1/2}`) with
its EOC and the semidiscrete entropy production (≈ 0 = EC). Writes
`results/shallowwater_2d_{quad,tri}.tex` and `results/shallowwater.txt`.
"""
function convergence_shallow_water_2d()
    g = 9.81
    H0, A2, B2, u0, v0 = 2.0, 0.2, 0.15, 0.25, 0.2

    θx(x, t) = 2π * (x - u0 * t)
    θy(y, t) = 2π * (y - v0 * t)
    h2(x, y, t) = H0 + A2 * sin(θx(x, t)) + B2 * sin(θy(y, t))
    ic(x, t, e) = (h = h2(x[1], x[2], t); SVector(h, h * u0, h * v0, 0.0))
    function src(u, x, t, e)
        h = h2(x[1], x[2], t)
        hx = A2 * 2π * cos(θx(x[1], t)); hy = B2 * 2π * cos(θy(x[2], t))
        return SVector(0.0, g * h * hx, g * h * hy, 0.0)
    end

    equations = ShallowWaterEquations2D(gravity = g)
    # fully entropy-conservative flux tuple (nonconservative part vanishes for flat bottom)
    VFLUX = (flux_wintermeyer_etal, flux_nonconservative_wintermeyer_etal)

    # Build a 2D SW semidiscretization on `element_type` (Quad/Tri) with degree `polydeg`, `cells²` mesh.
    function build_sw(element_type, polydeg, cells; source_terms = nothing)
        dg = DGMulti(polydeg = polydeg, element_type = element_type, approximation_type = SBP(),
                     surface_integral = SurfaceIntegralWeakForm(VFLUX),
                     volume_integral = VolumeIntegralFluxDifferencing(VFLUX))
        mesh = DGMultiMesh(dg, (cells, cells); coordinates_min = (0.0, 0.0),
                           coordinates_max = (1.0, 1.0), periodicity = true)
        semi = SemidiscretizationHyperbolic(mesh, equations, ic, dg; source_terms = source_terms,
                                            boundary_conditions = boundary_condition_periodic)
        return semi, 1.0 / cells, cells
    end

    degrees = (2, 3, 4)
    # Final time. The gravity waves here are ~3x faster than the fastest waves of the 2D Euler test and
    # the domain is half as wide, so at equal element counts this problem needs ~7x more time steps;
    # T = 0.25 keeps the cost reasonable and does not change the observed orders.
    T_final = 0.25

    io = IOBuffer()
    println(io, "Shallow water 2D, FLAT bathymetry, EC flux differencing " *
                "(flux_wintermeyer_etal). Manufactured solution, T=$T_final.\n")

    for (label, etype, cells) in (("DGSEM (Quad)", Quad(), (4, 8, 16, 32)),
                                  ("triangular (Tri)", Tri(), (4, 8, 16, 32)))
        height = Vector{EOCRow}[]
        for k in degrees
            build(nc) = build_sw(etype, k, nc; source_terms = src)
            rows = run_eoc(build, cells; tspan = (0.0, T_final), tol = 1e-12)
            prod = entropy_production(build_sw(etype, k, cells[2])[1])
            push!(height, fullstate(rows; vars = 1:3))   # (h, hu, hv); b ≡ 0 is not evolved
            println(io, text_table(rows; title = "$label, k=$k (h, hu, hv, b):",
                                   varnames = ["h", "hu", "hv", "b"], production = prod,
                                   fullstate_vars = 1:3))
            println(io)
        end
        tag = etype isa Tri ? "tri" : "quad"
        write(joinpath(RESULTS, "shallowwater_2d_$(tag).tex"),
              latex_table(merge_rows(height);
                caption = "Shallow water 2D, flat bathymetry, EC flux differencing, " *
                          "$label operators of degrees \$k = 2, 3, 4\$ " *
                          "(full-state \$L^2\$ error and EOC).",
                label = "tab:sw2d-$(tag)", varnames = ["k=$k" for k in degrees]))
    end

    write(joinpath(RESULTS, "shallowwater.txt"), String(take!(io)))
    print(read(joinpath(RESULTS, "shallowwater.txt"), String))
    println("convergence_shallow_water_2d done")
    return nothing
end


#####################################################################
# Compressible Euler, 2D (Section 6.5)

"""
    convergence_euler_2d()

Compressible Euler in 2D, manufactured solution (exact with a state-independent source), periodic
domain `[-1,1]²`, `T = 0.4`. EC flux differencing (`flux_ranocha`) on Cartesian tensor-product `Quad`
elements (DGSEM, FD-SBP, CGSEM) and on triangular (simplex) `Tri` SBP operators (genuinely
multidimensional, non-tensor-product). Reports the full-state L2 error (`M`-norm normalized by
`|Ω|^{1/2}`) with its EOC and the semidiscrete entropy production (≈ 0 = EC). Writes
`results/euler2d_*.tex` and the text logs.
"""
function convergence_euler_2d()
    equations = CompressibleEulerEquations2D(1.4)
    ic  = initial_condition_convergence_test
    src = source_terms_convergence_test
    xmin, xmax = -1.0, 1.0
    tspan = (0.0, 0.4)
    tol = 1e-12
    cells = (4, 8, 16, 32)          # element counts per direction (element-based operators)
    Ns = (8, 16, 32, 64)            # nodes per direction (single periodic FD-SBP block)
    degrees = (1, 2, 3, 4)
    orders = (2, 4, 6)
    degree_names = ["k=$k" for k in degrees]
    order_names = ["\\text{order $p}" for p in orders]

    # ===================== Cartesian (Quad) =====================
    ioc = IOBuffer()
    println(ioc, "Euler 2D, EC flux differencing, manufactured solution, T=0.4.\n")
    println(ioc, "=== Cartesian tensor-product Quad() elements ===\n")

    # DGSEM, degrees 1/2/3/4
    dg = Vector{EOCRow}[]
    for k in degrees
        build(nc) = build_dgsem(equations, ic; flux = flux_ranocha, polydeg = k, cells = nc,
                                xmin = xmin, xmax = xmax, ndims = 2, source_terms = src)
        rows = run_eoc(build, cells; tspan = tspan, tol = tol)
        prod = entropy_production(build_dgsem(equations, ic; flux = flux_ranocha, polydeg = k,
                                              cells = cells[2], xmin = xmin, xmax = xmax, ndims = 2)[1])
        push!(dg, fullstate(rows))
        println(ioc, text_table(rows; title = "DGSEM k=$k (rho,ρu,ρv,E):",
                                varnames = ["rho", "rhou", "rhov", "E"], production = prod,
                                fullstate_vars = Colon()))
        println(ioc)
    end
    write(joinpath(RESULTS, "euler2d_cartesian_dgsem.tex"),
          latex_table(merge_rows(dg);
            caption = "Euler 2D manufactured solution, EC flux differencing, DGSEM of degrees " *
                      "\$k = 1, 2, 3, 4\$ on Cartesian \\texttt{Quad} elements (full-state \$L^2\$ error and EOC).",
            label = "tab:euler2d-dgsem", varnames = degree_names))

    # FD-SBP, orders 2/4/6
    fd = Vector{EOCRow}[]
    for p in orders
        build(N) = build_fdsbp(equations, ic; flux = flux_ranocha, accuracy_order = p, N = N,
                               xmin = xmin, xmax = xmax, ndims = 2, source_terms = src)
        rows = run_eoc(build, Ns; tspan = tspan, tol = tol)
        prod = entropy_production(build_fdsbp(equations, ic; flux = flux_ranocha, accuracy_order = p,
                                              N = Ns[2], xmin = xmin, xmax = xmax, ndims = 2)[1])
        push!(fd, fullstate(rows))
        println(ioc, text_table(rows; title = "FD-SBP order $p (rho,ρu,ρv,E):", countname = "N_n",
                                varnames = ["rho", "rhou", "rhov", "E"], production = prod,
                                fullstate_vars = Colon()))
        println(ioc)
    end
    write(joinpath(RESULTS, "euler2d_fdsbp.tex"),
          latex_table(merge_rows(fd);
            caption = "Euler 2D manufactured solution, EC flux differencing, tensor products of periodic " *
                      "FD-SBP operators of orders 2, 4, 6; full-state \$L^2\$ error and EOC.",
            label = "tab:euler2d-fdsbp", countname = "N_n", varnames = order_names))

    # CGSEM, degrees 1/2/3/4 (continuous-Galerkin tensor-product elements)
    cg = Vector{EOCRow}[]
    for k in degrees
        build(nc) = build_cgsem(equations, ic; flux = flux_ranocha, polydeg = k, cells = nc,
                                xmin = xmin, xmax = xmax, ndims = 2, source_terms = src)
        rows = run_eoc(build, cells; tspan = tspan, tol = tol)
        prod = entropy_production(build_cgsem(equations, ic; flux = flux_ranocha, polydeg = k,
                                              cells = cells[2], xmin = xmin, xmax = xmax, ndims = 2)[1])
        push!(cg, fullstate(rows))
        println(ioc, text_table(rows; title = "CGSEM k=$k (rho,ρu,ρv,E):",
                                varnames = ["rho", "rhou", "rhov", "E"], production = prod,
                                fullstate_vars = Colon()))
        println(ioc)
    end
    write(joinpath(RESULTS, "euler2d_cgsem.tex"),
          latex_table(merge_rows(cg);
            caption = "Euler 2D manufactured solution, EC flux differencing, tensor-product CGSEM " *
                      "operators of degrees \$k = 1, 2, 3, 4\$; full-state \$L^2\$ error and EOC.",
            label = "tab:euler2d-cgsem", varnames = degree_names))

    write(joinpath(RESULTS, "euler2d_cartesian.txt"), String(take!(ioc)))

    # ===================== Triangular (Tri) =====================
    iot = IOBuffer()
    println(iot, "Euler 2D, triangular (simplex) SBP elements, manufactured solution, T=0.4.\n")
    tri = Vector{EOCRow}[]
    for k in degrees
        # verify EC on triangles (source-free) with an EC surface flux before the EOC study
        prod = entropy_production(build_tri(equations, ic; flux = flux_ranocha, polydeg = k,
                                            cells = cells[2], xmin = xmin, xmax = xmax)[1])
        build(nc) = build_tri(equations, ic; flux = flux_ranocha, polydeg = k, cells = nc,
                              xmin = xmin, xmax = xmax, source_terms = src)
        rows = run_eoc(build, cells; tspan = tspan, tol = tol)
        push!(tri, fullstate(rows))
        println(iot, text_table(rows; title = "triangular SBP k=$k (rho,ρu,ρv,E):",
                                varnames = ["rho", "rhou", "rhov", "E"], production = prod,
                                fullstate_vars = Colon()))
        println(iot)
    end
    write(joinpath(RESULTS, "euler2d_triangles.txt"), String(take!(iot)))
    write(joinpath(RESULTS, "euler2d_triangles.tex"),
          latex_table(merge_rows(tri);
            caption = "Euler 2D manufactured solution, EC flux differencing on triangular (simplex) SBP " *
                      "elements of degrees \$k = 1, 2, 3, 4\$ (full-state \$L^2\$ error and EOC).",
            label = "tab:euler2d-tri", varnames = degree_names))

    print(read(joinpath(RESULTS, "euler2d_cartesian.txt"), String))
    print(read(joinpath(RESULTS, "euler2d_triangles.txt"), String))
    println("convergence_euler_2d done")
    return nothing
end


#####################################################################
# Compressible Euler, 2D, curved mesh (Section 6.5)

# smooth periodic warping of the reference domain [-1,1]²  (warp vanishes on ∂[-1,1]²)
function curved_mapping(xi, eta)
    x = xi + 0.1 * sinpi(xi) * sinpi(eta)
    y = eta + 0.1 * sinpi(xi) * sinpi(eta)
    return SVector(x, y)
end

function build_curved(cells; polydeg = 3, source_terms = nothing,
                      ic = initial_condition_convergence_test)
    equations = CompressibleEulerEquations2D(1.4)
    dg = DGMulti(polydeg = polydeg, element_type = Quad(), approximation_type = SBP(),
                 surface_flux = flux_ranocha,
                 volume_integral = VolumeIntegralFluxDifferencing(flux_ranocha))
    mesh = DGMultiMesh(dg, (cells, cells), curved_mapping; periodicity = true)
    semi = SemidiscretizationHyperbolic(mesh, equations, ic, dg; source_terms = source_terms,
                                        boundary_conditions = boundary_condition_periodic)
    return semi, 2.0 / cells, cells
end

"""
    write_curved_mesh_tikz(path; cells, nsamples, scale)

Write a standalone TikZ picture (wrapped in a LaTeX `figure`, like the generated tables) of the curved
periodic mesh: the element boundaries are the images of the reference grid lines under
`curved_mapping`, sampled at `nsamples` points per element edge, and the dots are the nodes of the
`DGMultiMesh` used in the experiment (`mesh.md.x/y`), i.e. the nodes of the encapsulated operators.
No plotting package is needed, so the figure is reproducible with the pinned environment.
"""
function write_curved_mesh_tikz(path; cells = 4, nsamples = 24, scale = 3.4)
    semi, _, _ = build_curved(cells)
    mesh = Trixi.mesh_equations_solver_cache(semi)[1]
    md = mesh.md

    coord(xi, eta) = (p = curved_mapping(xi, eta); @sprintf("(%.4f,%.4f)", p[1], p[2]))
    gridline(fixed, dir) = join((dir === :xi ? coord(fixed, t) : coord(t, fixed)
                                 for t in range(-1, 1, length = cells * nsamples + 1)), " -- ")

    io = IOBuffer()
    println(io, "\\begin{figure}[!htb]")
    println(io, "  \\centering")
    println(io, "  \\begin{tikzpicture}[scale=$scale]")
    for k in 0:cells      # images of the reference grid lines = curved element boundaries
        c = -1 + 2 * k / cells
        println(io, "    \\draw[line width=0.4pt] ", gridline(c, :eta), ";")
        println(io, "    \\draw[line width=0.4pt] ", gridline(c, :xi), ";")
    end
    for i in eachindex(md.x)   # the actual mesh nodes of the encapsulated operators
        println(io, @sprintf("    \\fill (%.4f,%.4f) circle (0.35pt);", md.x[i], md.y[i]))
    end
    println(io, "  \\end{tikzpicture}")
    println(io, "  \\caption{Representative curved periodic mesh of the two-dimensional experiments: ",
                "the reference square \$[-1,1]^2\$ with \$$cells \\times $cells\$ elements, warped by ",
                "\$x = \\xi + 0.1 \\sin(\\pi \\xi) \\sin(\\pi \\eta)\$, ",
                "\$y = \\eta + 0.1 \\sin(\\pi \\xi) \\sin(\\pi \\eta)\$. ",
                "The dots are the nodes of the encapsulated degree-3 operators. ",
                "The warp vanishes on \$\\partial [-1,1]^2\$, so opposite edges still match and the ",
                "mesh is periodic.}")
    println(io, "  \\label{fig:curved-mesh}")
    println(io, "\\end{figure}")
    write(path, String(take!(io)))
end

"""
    convergence_euler_2d_curved()

Compressible Euler in 2D on a smoothly curved periodic grid (encapsulated operators). Validates the
appendix on encapsulated operators: on curved grids the zero-row-sum assumption is exactly the
discrete metric identities / geometric conservation law (free-stream preservation). The reference
`[-1,1]²` is warped by a periodic-compatible mapping. Reports (i) free-stream preservation — a
constant state has machine-zero residual — (ii) the semidiscrete entropy production, and (iii) the
manufactured-solution EOC for DGSEM degrees 2/3/4. Writes the curved-mesh TikZ figure
`results/curved_mesh.tex`, the table `results/euler2d_curved.tex`, and the text log.
"""
function convergence_euler_2d_curved()
    io = IOBuffer()
    println(io, "Euler 2D on a curved periodic grid (encapsulated operators), DGSEM k=3, T=0.4.\n")

    # (0) representative picture of the curved mesh for the paper
    write_curved_mesh_tikz(joinpath(RESULTS, "curved_mesh.tex"); cells = 4)
    println(io, "curved-mesh figure written to results/curved_mesh.tex (4x4 elements)\n")

    # (i) free-stream preservation: a constant state must have a machine-zero residual (discrete GCL)
    const_ic(x, t, e) = SVector(1.2, 0.3, -0.2, 5.0)
    semi_fs, _, _ = build_curved(8; ic = const_ic)
    u0 = compute_coefficients(0.0, semi_fs)
    du = similar(u0); Trixi.rhs!(du, u0, semi_fs, 0.0)
    fs_res = maximum(abs, reduce(vcat, du))
    println(io, "free-stream preservation: max|RHS(constant state)| = ", fs_res,
            "  (discrete metric identities / GCL hold)")

    # (ii) entropy conservation on the curved grid (source-free)
    prod = entropy_production(build_curved(8)[1])
    println(io, "entropy production (curved, source-free) = ", prod, "\n")

    # (iii) manufactured-solution EOC for degrees 2/3/4
    degrees = (2, 3, 4)
    curved = Vector{EOCRow}[]
    for k in degrees
        build(nc) = build_curved(nc; polydeg = k, source_terms = source_terms_convergence_test)
        rows = run_eoc(build, (4, 8, 16, 32); tspan = (0.0, 0.4), tol = 1e-12)
        push!(curved, fullstate(rows))
        println(io, text_table(rows; title = "DGSEM k=$k, curved grid (rho,ρu,ρv,E):",
                               varnames = ["rho", "rhou", "rhov", "E"],
                               production = entropy_production(build_curved(8; polydeg = k)[1]),
                               fullstate_vars = Colon()))
        println(io)
    end

    write(joinpath(RESULTS, "euler2d_curved.txt"), String(take!(io)))
    write(joinpath(RESULTS, "euler2d_curved.tex"),
          latex_table(merge_rows(curved);
            caption = "Euler 2D manufactured solution on a smoothly curved periodic grid, EC flux " *
                      "differencing, DGSEM of degrees \$k = 2, 3, 4\$ (full-state \$L^2\$ error and EOC).",
            label = "tab:euler2d-curved", varnames = ["k=$k" for k in degrees]))
    print(read(joinpath(RESULTS, "euler2d_curved.txt"), String))
    println("convergence_euler_2d_curved done")
    return nothing
end


#####################################################################
# Compressible Euler, 1D: positivity without limiting

# (I) Density wave of Gassner, Svärd & Hindenlang (2022, eq. (50)) on [-1, 1]:
# ρ = 1 + 0.98 sin(2π(x − v t)), v = 0.1, p = 20; exact and source-free, min ρ = 0.02.
function euler1d_density_wave_small_density(x, t, eq)
    rho = 1 + 0.98 * sinpi(2 * (x[1] - 0.1 * t))
    return prim2cons(SVector(rho, 0.1, 20.0), eq)
end

# (II) Manufactured solution with small density and pressure on [-1, 1], θ = 2π(x − v t):
# ρ = 1 + 0.98 sin θ, v = 0.1, p = 0.01 (1 + 0.5 sin θ), i.e. min ρ = 0.02 and min p = 0.005 (at the
# same location). It is exact for the Euler equations with the state-independent source
# s = ∂ₜu + ∂ₓf(u), which `source_terms_euler1d_small_pressure` evaluates by automatic differentiation.
function euler1d_small_pressure(x, t, eq)
    sθ = sinpi(2 * (x[1] - 0.1 * t))
    return prim2cons(SVector(1 + 0.98 * sθ, 0.1 + zero(sθ), 0.01 * (1 + 0.5 * sθ)), eq)
end

function source_terms_euler1d_small_pressure(u, x, t, eq)
    ut = ForwardDiff.derivative(τ -> euler1d_small_pressure(x, τ, eq), t)
    fx = ForwardDiff.derivative(ξ -> flux(euler1d_small_pressure(SVector(ξ), t, eq), 1, eq), x[1])
    return ut + fx
end

"""
    positivity_run(semi, T; tol, alg)

Integrate the 1D Euler semidiscretization `semi` on `[0, T]` as in `solve_semi` (`RDPK3SpFSAL49` with
error-based step-size control, `abstol = reltol = tol`) and record the minimum nodal density and the
range of the nodal pressure over the initial state and the states after all *accepted* steps (rejected
trial stages are not part of the computed solution), together with the minima of the exact solution at
the nodes and the same times. A failed solve (unsuccessful return code, e.g. a step size below the
minimum after repeated rejections of non-finite stages, or a `DomainError`) is reported as a crash at
the last accepted time `t_end` with its `retcode`. An accepted state with a non-positive or non-finite
density or pressure without a solver failure throws an error.
"""
function positivity_run(semi, T; tol, alg = DEFAULT_ALG)
    ode = semidiscretize(semi, (0.0, T))
    mesh, equations, _, _ = Trixi.mesh_equations_solver_cache(semi)
    x = mesh.md.x
    exact = semi.initial_condition
    rho_min = Inf; p_min = Inf; p_max = -Inf
    rho_min_exact = Inf; p_min_exact = Inf
    t_accepted = 0.0
    nonpositive = false
    function record!(u_ode, t)
        u = Trixi.wrap_array(u_ode, semi)
        for i in eachindex(u, x)
            rho = u[i][1]
            p = pressure(u[i], equations)
            (rho > 0 && p > 0 && isfinite(rho) && isfinite(p)) || (nonpositive = true)
            rho_min = min(rho_min, rho); p_min = min(p_min, p); p_max = max(p_max, p)
            ue = exact(SVector(x[i]), t, equations)
            rho_min_exact = min(rho_min_exact, ue[1])
            p_min_exact = min(p_min_exact, pressure(ue, equations))
        end
        t_accepted = t
        return nothing
    end
    record!(ode.u0, first(ode.tspan))
    # called after every accepted step
    function affect!(integrator)
        record!(integrator.u, integrator.t)
        nonpositive && terminate!(integrator)
        u_modified!(integrator, false)
        return nothing
    end
    callback = DiscreteCallback((u, t, integrator) -> true, affect!; save_positions = (false, false))
    retcode = "Success"
    naccept = 0
    try
        sol = solve(ode, alg; abstol = tol, reltol = tol, callback, save_everystep = false,
                    maxiters = 10^8)
        retcode = string(sol.retcode)
        naccept = sol.stats.naccept
    catch err
        err isa DomainError || rethrow()
        retcode = "DomainError"
    end
    nonpositive && error("accepted state with non-positive or non-finite density or pressure at ",
                         "t = $t_accepted without a solver failure")
    crashed = retcode != "Success"
    t_end = crashed ? t_accepted : T
    return (; crashed, t_end, retcode, rho_min, p_min, p_max, rho_min_exact, p_min_exact, naccept)
end

"""
    positivity_euler_1d(; T = 5.0, tol = 1e-12)

Positivity of EC flux differencing (`flux_ranocha` in the volume and at interfaces, no dissipation,
no limiter) for smooth 1D Euler solutions with small density and pressure on `[-1, 1]`:
(I) the density wave `ρ = 1 + 0.98 sin(2π(x − 0.1 t))`, `v = 0.1`, `p = 20`, and (II) a manufactured
solution with `ρ = 1 + 0.98 sin θ`, `v = 0.1`, `p = 0.01 (1 + 0.5 sin θ)`, `θ = 2π(x − 0.1 t)`. For
DGSEM of degrees 2 and 3 refined in the number of elements and the periodic FD-SBP operator of order 4
refined in the number of nodes, reports the minimum nodal density and pressure over the accepted time
steps on `[0, T]` (`RDPK3SpFSAL49`, `abstol = reltol = tol`, see `positivity_run`), or the time and
return code of a solver failure. All runs are repeated with `tol / 10` to check that the temporal error
does not affect the reported values.
Writes `results/euler1d_positivity.tex` and `results/euler1d_positivity.txt`.
"""
function positivity_euler_1d(; T = 5.0, tol = 1e-12)
    equations = CompressibleEulerEquations1D(1.4)
    xmin, xmax = -1.0, 1.0
    tests = ((ic = euler1d_density_wave_small_density, src = nothing),
             (ic = euler1d_small_pressure, src = source_terms_euler1d_small_pressure))
    # For k = 2 the coarsest mesh starts at 4 elements: with 2 elements, the nodes of degree 2 sample
    # ρ(0, ·) only where sin(2πx) = 0, so the discrete initial density of test (I) is constant.
    configs = (
        (name = "DGSEM \$k = 2\$", tag = "DGSEM k=2", count = (4, 8, 16, 32, 64),
         build = (ic, src, n) -> build_dgsem(equations, ic; flux = flux_ranocha, polydeg = 2, cells = n,
                                             xmin, xmax, source_terms = src)),
        (name = "DGSEM \$k = 3\$", tag = "DGSEM k=3", count = (2, 4, 8, 16, 32, 64),
         build = (ic, src, n) -> build_dgsem(equations, ic; flux = flux_ranocha, polydeg = 3, cells = n,
                                             xmin, xmax, source_terms = src)),
        (name = "FD-SBP order 4", tag = "FD-SBP order 4", count = (16, 32, 64, 128, 256),
         build = (ic, src, n) -> build_fdsbp(equations, ic; flux = flux_ranocha, accuracy_order = 4,
                                             N = n, xmin, xmax, source_terms = src)))

    io = IOBuffer()
    println(io, "Euler 1D positivity without limiting, EC flux differencing (flux_ranocha volume and ",
            "surface flux), T = $T,\nRDPK3SpFSAL49 with abstol = reltol = $tol and a check with ",
            "abstol = reltol = $(tol / 10).")
    println(io, "(I)  density wave rho = 1 + 0.98 sin(2π(x − 0.1t)), v = 0.1, p = 20 on [-1, 1]")
    println(io, "(II) manufactured rho = 1 + 0.98 sin θ, v = 0.1, p = 0.01 (1 + 0.5 sin θ), θ = 2π(x − 0.1t)\n")
    println(io, "minima over the initial state and all accepted steps; 'crash' = solver failure (retcode) ",
            "at the last accepted time t")
    println(io, "rel. diff. = max relative difference of rho_min, p_min (or crash time) between tol and tol/10\n")

    results = Dict{Tuple{Int, Int, Int}, Any}()
    max_reldiff = 0.0
    for (c, cfg) in enumerate(configs)
        println(io, cfg.tag, ":")
        for (k, test) in enumerate(tests)
            println(io, "  test ", k == 1 ? "(I)" : "(II)")
            for n in cfg.count
                semi, h, _ = cfg.build(test.ic, test.src, n)
                runtime = @elapsed r = positivity_run(semi, T; tol)
                semi2, _, _ = cfg.build(test.ic, test.src, n)
                r2 = positivity_run(semi2, T; tol = tol / 10)
                r.crashed == r2.crashed ||
                    error("crash status depends on the tolerance: $(cfg.tag), test $k, n = $n")
                reldiff = r.crashed ? abs(r.t_end - r2.t_end) / r.t_end :
                          max(abs(r.rho_min - r2.rho_min) / r.rho_min, abs(r.p_min - r2.p_min) / r.p_min)
                max_reldiff = max(max_reldiff, reldiff)
                results[(c, k, n)] = r
                if r.crashed
                    line = @sprintf("    n = %4d  h = %.4e  crash t = %.4f (%s)  (tol/10: t = %.4f, %s)",
                                    n, h, r.t_end, r.retcode, r2.t_end, r2.retcode)
                else
                    line = @sprintf("    n = %4d  h = %.4e  rho_min = %.6e  p_min = %.6e  p_max = %.6e",
                                    n, h, r.rho_min, r.p_min, r.p_max) *
                           @sprintf("  exact nodal minima: rho %.6e  p %.6e", r.rho_min_exact,
                                    r.p_min_exact)
                end
                println(io, line, @sprintf("  rel. diff. %.1e  accepted steps %d  (%.1f s)", reldiff,
                                           r.naccept, runtime))
            end
        end
        println(io)
    end
    println(io, @sprintf("max relative difference between tol = %g and tol = %g: %.2e", tol, tol / 10,
                         max_reldiff))

    # LaTeX table: one row per operator and refinement count, columns (I) min ρ, (II) min ρ, min p
    tex = IOBuffer()
    println(tex, "\\begin{table}[!htb]")
    println(tex, "  \\centering")
    println(tex, "  \\caption{Euler 1D without limiting, EC flux differencing: minimum nodal density ",
            "and pressure over the accepted time steps on \$[0, $(@sprintf("%g", T))]\$ for ",
            "(I) the density wave \$\\rho = 1 + 0.98 \\sin(2 \\pi (x - v t))\$, \$v = 0.1\$, \$p = 20\$ ",
            "and (II) the manufactured solution \$\\rho = 1 + 0.98 \\sin \\theta\$, \$v = 0.1\$, ",
            "\$p = 0.01 (1 + 0.5 \\sin \\theta)\$, \$\\theta = 2 \\pi (x - v t)\$. ",
            "The time given is that of the last accepted step. ",
            "\$N_e\$ is the number of elements (DGSEM) and \$N_n\$ the number of nodes (FD-SBP).}")
    println(tex, "  \\label{tab:euler1d-positivity}")
    println(tex, "  \\begin{tabular}{lrccc}")
    println(tex, "    \\toprule")
    println(tex, "     & & (I) & \\multicolumn{2}{c}{(II)} \\\\")
    println(tex, "    operator & \$N_e\$ / \$N_n\$ & \$\\min \\rho\$ & \$\\min \\rho\$ & \$\\min p\$ \\\\")
    println(tex, "    \\midrule")
    for (c, cfg) in enumerate(configs)
        c > 1 && println(tex, "    \\midrule")
        for (i, n) in enumerate(cfg.count)
            line = "    " * (i == 1 ? cfg.name : "") * " & $n"
            for k in eachindex(tests)
                r = results[(c, k, n)]
                ncols = k == 1 ? 1 : 2
                if r.crashed
                    line *= " & \\multicolumn{$ncols}{c}{crash at \$t = " * @sprintf("%.2f", r.t_end) * "\$}"
                else
                    line *= @sprintf(" & %.3e", r.rho_min)
                    k == 2 && (line *= @sprintf(" & %.3e", r.p_min))
                end
            end
            println(tex, line, " \\\\")
        end
    end
    println(tex, "    \\midrule")
    println(tex, "    exact & & 2.000e-02 & 2.000e-02 & 5.000e-03 \\\\")
    println(tex, "    \\bottomrule")
    println(tex, "  \\end{tabular}")
    println(tex, "\\end{table}")

    write(joinpath(RESULTS, "euler1d_positivity.txt"), String(take!(io)))
    write(joinpath(RESULTS, "euler1d_positivity.tex"), String(take!(tex)))
    print(read(joinpath(RESULTS, "euler1d_positivity.txt"), String))
    println("positivity_euler_1d done")
    return nothing
end


#####################################################################
# Compressible Euler, 1D: discrete relative entropy and nonlinear remainder

"""
    assembled_fdsbp(accuracy_order, N; xmin, xmax)

Assembled matrices of the periodic FD-SBP operator `D` of `accuracy_order` on `N` nodes: the diagonal
of the norm matrix `m` (`M = Diagonal(m)`), `Q = M D` (skew-symmetric), its transpose `Qt` as a sparse
matrix (column `i` of `Qt` holds the nonzeros of row `i` of `Q`), and the nodes `x`.
"""
function assembled_fdsbp(accuracy_order, N; xmin, xmax)
    D = periodic_derivative_operator(derivative_order = 1, accuracy_order = accuracy_order,
                                     xmin = xmin, xmax = xmax, N = N)
    m = mass_matrix(D) * ones(N)
    Q = Diagonal(m) * Matrix(D)
    maximum(abs, Q + Q') < 1e-12 * maximum(abs, Q) || error("Q is not skew-symmetric")
    Qt = sparse(Matrix(Q'))
    droptol!(Qt, 0.0)
    return (; m, Q, Qt, x = collect(grid(D)), h = (xmax - xmin) / N)
end

"""
    rhs_assembled!(du, u, scheme, t)

Flux-differencing semidiscretization `m_i du_i/dt + 2 Σ_j Q_ij f^S(u_i, u_j) = m_i s(t, x_i)` of the
1D Euler equations with the assembled FD-SBP matrices of `scheme` (see `assembled_fdsbp`), the EC flux
`flux_ranocha`, and Trixi.jl's `source_terms_convergence_test`. The state `u` is a flat vector of the
conserved variables at the nodes.
"""
function rhs_assembled!(du, u, scheme, t)
    (; m, Qt, x, equations) = scheme
    U = reinterpret(SVector{3, eltype(u)}, u)
    dU = reinterpret(SVector{3, eltype(du)}, du)
    rows = rowvals(Qt)
    vals = nonzeros(Qt)
    for i in eachindex(U, dU, x, m)
        acc = zero(eltype(U))
        for k in nzrange(Qt, i)
            acc += vals[k] * flux_ranocha(U[i], U[rows[k]], 1, equations)
        end
        dU[i] = -2 * acc / m[i] +
                source_terms_convergence_test(U[i], SVector(x[i]), t, equations)
    end
    return nothing
end

# Three-point Gauss--Legendre rule on [0, 1]
const GAUSS3_NODES = (0.5 - sqrt(15) / 10, 0.5, 0.5 + sqrt(15) / 10)
const GAUSS3_WEIGHTS = (5 / 18, 8 / 18, 5 / 18)

"""
    taylor_remainder2(g)

Second-order Taylor remainder `g(1) − g(0) − g'(0) = ∫₀¹ (1 − s) g''(s) ds` of a smooth function
`g` of one variable, with `g''` from nested forward-mode automatic differentiation and the integral
from a three-point Gauss--Legendre rule. With `g(s) = U(u + s e)` this is the pointwise relative entropy,
with `g(s) = f^S(u_i + s e_i, u_j + s e_j)` the flux remainder `r_ij`. Unlike the difference formula,
it has no cancellation: it stays accurate relative to its size when the remainder (`O(|e|^2)`) is far
below the rounding error of `g(0)`. The quadrature error is `f⁽⁶⁾(ξ) / 2016000` for some `ξ ∈ (0, 1)`,
with `f(s) = (1 − s) g''(s)` and `f⁽⁶⁾ = (1 − s) g⁽⁸⁾ − 6 g⁽⁷⁾`. Since `g⁽ᵏ⁾ = O(|e|^k)`, this is
relative `O(|e|^5)` compared to the remainder `O(|e|^2)`.
"""
function taylor_remainder2(g)
    d2(s) = ForwardDiff.derivative(σ -> ForwardDiff.derivative(g, σ), s)
    return sum(w * (1 - s) * d2(s) for (s, w) in zip(GAUSS3_NODES, GAUSS3_WEIGHTS))
end

"""
    relative_entropy_terms(scheme, uh, t)

For the numerical state `uh` (vector of `SVector`s) at time `t` and the nodal samples `u_i` of the
exact solution, return the discrete relative entropy `E = Σ_i m_i (U(uh_i) − U(u_i) − w(u_i)ᵀ e_i)`
(both via `taylor_remainder2` and via the difference formula, `E_diff`), the squared norm
`e2 = ‖e‖_M^2 = Σ_i m_i |e_i|^2`, and the nonlinear remainder
`R = Σ_{i,j} (w_i − w_j)ᵀ Q_ij r_ij` with the exact entropy variables `w_i = w(u_i)` and the
second-order Taylor remainders `r_ij` of `flux_ranocha` around `(u_i, u_j)`.
"""
function relative_entropy_terms(scheme, uh, t)
    (; m, Qt, x, equations) = scheme
    u = [initial_condition_convergence_test(SVector(xi), t, equations) for xi in x]
    e = uh .- u
    w = [cons2entropy(ui, equations) for ui in u]
    E = sum(m[i] * taylor_remainder2(s -> entropy_math(u[i] + s * e[i], equations))
            for i in eachindex(m, u, e))
    E_diff = sum(m[i] * (entropy_math(uh[i], equations) - entropy_math(u[i], equations) -
                         dot(w[i], e[i])) for i in eachindex(m, u, e))
    e2 = sum(m[i] * sum(abs2, e[i]) for i in eachindex(m, e))
    rows = rowvals(Qt)
    vals = nonzeros(Qt)
    R = 0.0
    for i in eachindex(u, e, w)
        for k in nzrange(Qt, i)
            j = rows[k]
            r = taylor_remainder2(s -> flux_ranocha(u[i] + s * e[i], u[j] + s * e[j], 1, equations))
            R += vals[k] * dot(w[i] - w[j], r)
        end
    end
    return (; E, E_diff, e2, R)
end

"""
    relative_entropy_run(accuracy_order, N; T, dt_out, tol)

Solve the 1D Euler manufactured problem of `convergence_euler_1d` (B) (`[0, 2]`, `T = 0.5`) with
`rhs_assembled!` and `RDPK3SpFSAL49` (`abstol = reltol = tol`), stepping exactly onto the output times
`0:dt_out:T`. At each output time, return the terms of `relative_entropy_terms` and the norm
`δ = ‖u_h(tol) − u_h(tol/10)‖_M` of the difference to a second solve with ten times smaller tolerance
(an estimate of the non-spatial error in `u_h`). Also return the per-variable L2 errors at `T` in
Trixi.jl's normalization (divided by `|Ω|^{1/2}`).
"""
function relative_entropy_run(accuracy_order, N; T = 0.5, dt_out = 0.005, tol = 1e-14)
    equations = CompressibleEulerEquations1D(1.4)
    scheme = (; assembled_fdsbp(accuracy_order, N; xmin = 0.0, xmax = 2.0)..., equations)
    u0 = reduce(vcat, [initial_condition_convergence_test(SVector(xi), 0.0, equations)
                       for xi in scheme.x])
    ts = collect(range(0.0, T, step = dt_out))
    prob = ODEProblem(rhs_assembled!, u0, (0.0, T), scheme)
    sols = [solve(prob, RDPK3SpFSAL49(); abstol = τ, reltol = τ, saveat = ts, tstops = ts,
                  maxiters = 10^8) for τ in (tol, tol / 10)]
    all(sol -> sol.t ≈ ts, sols) || error("solution not saved at the output times")
    terms = map(eachindex(ts)) do n
        uh = collect(reinterpret(SVector{3, Float64}, sols[1].u[n]))
        uh_ref = reinterpret(SVector{3, Float64}, sols[2].u[n])
        δ = sqrt(sum(scheme.m[i] * sum(abs2, uh[i] - uh_ref[i]) for i in eachindex(uh)))
        return (; relative_entropy_terms(scheme, uh, ts[n])..., δ)
    end
    uT = reinterpret(SVector{3, Float64}, sols[1].u[end])
    eT = [uT[i] - initial_condition_convergence_test(SVector(scheme.x[i]), T, equations)
          for i in eachindex(uT)]
    l2 = [sqrt(sum(scheme.m[i] * eT[i][k]^2 for i in eachindex(eT)) / sum(scheme.m)) for k in 1:3]
    return (; ts, terms, l2, h = scheme.h)
end

"""
    relative_entropy_diagnostics_euler_1d()

Discrete relative entropy and nonlinear remainder for the 1D Euler manufactured solution of
`convergence_euler_1d` (B) (`ρ = ρv = 2 + 0.1 sin(π(x − t))`, `ρe = ρ^2` on `[0, 2]`, `T = 0.5`),
discretized with periodic FD-SBP operators of orders 2, 4, 6 assembled as matrices (`rhs_assembled!`).
(a) Consistency check: the per-variable L2 errors at `T` are compared with Trixi.jl's (`build_fdsbp`).
(b) The relative entropy `E_h(T)` and `‖e(T)‖_M^2` against `h` (figure
`results/euler1d_relative_entropy.pdf`).
(c) The ratio `|Σ_{i,j} (w_i − w_j)ᵀ Q_ij r_ij| / E_h` of the structural remainder bound, and the ratio
`E_h / ‖e‖_M^2`, at the output times `t = 0.005, 0.01, …, 0.5`. Output times enter the maxima only if
the non-spatial error estimate satisfies `δ ≤ 0.01 ‖e‖_M` (`E_h(0) = 0` for nodal initial data, and
at early times on fine meshes `e` is not yet resolved against the temporal and rounding errors).
Writes `results/euler1d_remainder_ratio.tex`, `results/euler1d_relative_entropy.pdf`, and
`results/euler1d_relative_entropy.txt`.
"""
function relative_entropy_diagnostics_euler_1d()
    equations = CompressibleEulerEquations1D(1.4)
    orders = (2, 4, 6)
    Ns = (16, 32, 64, 128)
    T = 0.5
    io = IOBuffer()
    println(io, "Euler 1D manufactured solution (convergence_euler_1d (B)), T = $T, assembled periodic ",
            "FD-SBP matrices,\nflux_ranocha, entropy U = entropy_math = -rho s/(gamma-1), w = cons2entropy, ",
            "RDPK3SpFSAL49 with tol = 1e-14\n(output times 0:0.005:0.5 hit exactly; non-spatial error ",
            "estimate delta from a second solve with tol = 1e-15).\n",
            "Consistency check: Trixi.jl (build_fdsbp, DGMulti) solved with tol = 1e-15.\n")

    results = Dict{Tuple{Int, Int}, Any}()
    for p in orders, N in Ns
        runtime = @elapsed results[(p, N)] = relative_entropy_run(p, N; T)
        r = results[(p, N)]
        # consistency check against Trixi.jl's DGMulti FD-SBP implementation
        semi, _, _ = build_fdsbp(equations, initial_condition_convergence_test; flux = flux_ranocha,
                                 accuracy_order = p, N = N, xmin = 0.0, xmax = 2.0,
                                 source_terms = source_terms_convergence_test)
        l2_trixi = l2_error(semi, solve_semi(semi, (0.0, T); tol = 1e-15))
        reldiff = maximum(abs.(r.l2 .- l2_trixi) ./ l2_trixi)
        println(io, @sprintf("order %d, N = %3d: L2 (rho, rhov, E) assembled = %.6e %.6e %.6e, ",
                             p, N, r.l2...),
                @sprintf("Trixi = %.6e %.6e %.6e, max rel. diff. %.1e  (%.1f s)",
                         l2_trixi..., reldiff, runtime))
    end
    println(io)
    println(io, "Columns: E_h, |e|_M^2, |R| = |sum_ij (w_i - w_j)^T Q_ij r_ij| at T; max |R|/E_h and min/max ",
            "E_h/|e|_M^2 over the #t admissible output times\n(t > 0, E_h > 0, delta <= 0.01 |e|_M); ",
            "max relE = max relative difference between E_h from the cancellation-free formula and from\n",
            "the difference formula U(u_h) - U(u) - w(u)^T e (large values: cancellation in the latter).\n")

    # (c) ratios over the admissible output times
    ratio_rows = Vector{EOCRow}[]
    for p in orders
        rows = EOCRow[]
        println(io, "order $p:")
        println(io, @sprintf("  %4s %10s | %11s %11s %11s | %9s %9s %9s %5s | %11s",
                             "N", "h", "E_h(T)", "|e(T)|_M^2", "|R(T)|", "max R/E", "min E/e2",
                             "max E/e2", "#t", "max relE"))
        for N in Ns
            r = results[(p, N)]
            ok = [n > 1 && tm.E > 0 && tm.δ <= 0.01 * sqrt(tm.e2) for (n, tm) in enumerate(r.terms)]
            any(ok) || error("no admissible output time for order $p, N = $N")
            adm = r.terms[ok]
            ratio = maximum(abs(tm.R) / tm.E for tm in adm)
            equiv = [tm.E / tm.e2 for tm in adm]
            # agreement of the cancellation-free relative entropy with the difference formula
            relE = maximum(abs(tm.E - tm.E_diff) / tm.E for tm in adm)
            fin = r.terms[end]
            println(io, @sprintf("  %4d %10.4e | %11.4e %11.4e %11.4e | %9.4f %9.4f %9.4f %5d | %11.2e",
                                 N, r.h, fin.E, fin.e2, abs(fin.R), ratio, minimum(equiv),
                                 maximum(equiv), count(ok), relE))
            push!(rows, EOCRow(r.h, N, [ratio, maximum(equiv)], [NaN, NaN]))
        end
        # slopes of E_h(T) and ‖e(T)‖_M^2 between successive meshes
        for k in 2:length(Ns)
            a, b = results[(p, Ns[k - 1])], results[(p, Ns[k])]
            sE = log(a.terms[end].E / b.terms[end].E) / log(a.h / b.h)
            se = log(a.terms[end].e2 / b.terms[end].e2) / log(a.h / b.h)
            println(io, @sprintf("  slopes N = %3d -> %3d: E_h(T) %.2f, |e(T)|_M^2 %.2f",
                                 Ns[k - 1], Ns[k], sE, se))
        end
        println(io)
        push!(ratio_rows, rows)
    end

    # table: for each order, max_t |R| / E_h and max_t E_h / ‖e‖_M^2
    tex = IOBuffer()
    println(tex, "\\begin{table}[!htb]")
    println(tex, "  \\centering")
    println(tex, "  \\caption{Euler 1D manufactured solution, EC flux differencing with periodic FD-SBP ",
            "operators of orders 2, 4, 6: maxima over the output times \$t \\in (0, 0.5]\$ of the ratio ",
            "\$|\\sum_{i,j} (\\wsol_i - \\wsol_j)^T Q_{ij} r_{ij}| / E_h\$ of the nonlinear remainder and the ",
            "relative entropy, and of \$E_h / \\|\\vnum - \\vsol\\|_M^2\$.}")
    println(tex, "  \\label{tab:euler1d-remainder-ratio}")
    println(tex, "  \\begin{tabular}{cc", repeat("cc", length(orders)), "}")
    println(tex, "    \\toprule")
    println(tex, "    \$h\$ & \$N_n\$", join(" & \\multicolumn{2}{c}{order $p}" for p in orders), " \\\\")
    println(tex, "     & ", repeat(" & ratio & \$E_h / \\|\\vnum - \\vsol\\|_M^2\$", length(orders)), " \\\\")
    println(tex, "    \\midrule")
    for (i, N) in enumerate(Ns)
        line = @sprintf("    %.3e & %d", ratio_rows[1][i].h, N)
        for rows in ratio_rows
            line *= @sprintf(" & %.3f & %.3f", rows[i].l2[1], rows[i].l2[2])
        end
        println(tex, line, " \\\\")
    end
    println(tex, "    \\bottomrule")
    println(tex, "  \\end{tabular}")
    println(tex, "\\end{table}")

    # (b) figure: E_h(T) and ‖e(T)‖_M^2 against h
    hs = [results[(orders[1], N)].h for N in Ns]
    # Color encodes the order, line style and marker the error measure; the legend lists the
    # two attributes separately instead of all combinations.
    fig = Figure(size = (920, 437))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10, xlabel = L"h",
              ylabel = L"\text{error measure at } t = %$T",
              xticks = (hs, [L"2^{%$(round(Int, log2(h)))}" for h in hs]))
    colors = CairoMakie.Makie.wong_colors()
    measures = ((key = :e2, linestyle = :solid, marker = :circle, label = L"\Vert \mathbf{u}^h - \mathbf{u} \Vert_M^2"),
                (key = :E, linestyle = :dash, marker = :xcross, label = L"E_h"))
    for (c, p) in enumerate(orders), m in measures
        values = [getproperty(results[(p, N)].terms[end], m.key) for N in Ns]
        scatterlines!(ax, hs, values; color = colors[c], linestyle = m.linestyle, marker = m.marker)
    end
    order_entries = [LineElement(; color = colors[c], linestyle = :solid) for c in eachindex(orders)]
    measure_entries = [[LineElement(; color = :black, linestyle = m.linestyle),
                        MarkerElement(; color = :black, marker = m.marker)] for m in measures]
    Legend(fig[1, 2], vcat(order_entries, measure_entries),
           vcat([L"\text{order } %$p" for p in orders], [m.label for m in measures]);
           framevisible = false, patchsize = (40, 20))
    save(joinpath(RESULTS, "euler1d_relative_entropy.pdf"), fig)

    write(joinpath(RESULTS, "euler1d_relative_entropy.txt"), String(take!(io)))
    write(joinpath(RESULTS, "euler1d_remainder_ratio.tex"), String(take!(tex)))
    print(read(joinpath(RESULTS, "euler1d_relative_entropy.txt"), String))
    println("relative_entropy_diagnostics_euler_1d done")
    return nothing
end


#####################################################################
# Run everything

"""
    run_all()

Regenerate every `results/*.tex` table and `*.txt` log for the paper's numerical section by running
all experiments in sequence. Start Julia with `--threads=auto` to speed up the two-dimensional cases.
"""
function run_all()
    entropy_conservation()
    convergence_burgers_1d()
    convergence_euler_1d()
    convergence_shallow_water_2d()
    convergence_euler_2d()
    convergence_euler_2d_curved()
    positivity_euler_1d()
    relative_entropy_diagnostics_euler_1d()
    println("\nAll experiments complete; see results/*.tex and results/*.txt.")
    return nothing
end
