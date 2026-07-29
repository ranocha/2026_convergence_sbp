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
                                 derivative_operator, MattssonAlmquistVanDerWeide2018Accurate

using OrdinaryDiffEqLowStorageRK: RDPK3SpFSAL49, solve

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
# measure the discrete `L2` (= `M`-norm) error against a smooth reference solution. Trixi's discrete
# `L2` error uses the SBP/DG mass-matrix quadrature, i.e. it is exactly the `M`-norm of the theorem,
# so the EOC columns verify `‖u_h − u_I‖_M = O(h^p)`.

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

Discrete L2 (= M-norm) error of the final state against the analytic solution stored in `semi`.
Uses Trixi.jl's `AnalysisCallback`, whose L2 norm is the mass-matrix quadrature norm.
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

# density-component (variable 1) rows for a merged multi-column table
dens(rows) = [EOCRow(r.h, r.n, [r.l2[1]], [r.eoc[1]]) for r in rows]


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

"Plain-text convergence table for logs."
function text_table(rows::Vector{EOCRow}; title = "", varnames = ["u"], production = NaN,
                    countname = "N_e")
    io = IOBuffer()
    isempty(title) || println(io, title)
    nv = length(varnames)
    header = @sprintf("%-12s %6s", "h", countname)
    for v in varnames
        header *= @sprintf(" | %-12s %6s", "L2[$v]", "EOC")
    end
    println(io, header)
    for row in rows
        line = @sprintf("%-12.4e %6d", row.h, row.n)
        for j in 1:nv
            eoc = isnan(row.eoc[j]) ? "  ---" : @sprintf("%5.2f", row.eoc[j])
            line *= @sprintf(" | %-12.4e %6s", row.l2[j], eoc)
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
on `[0,1]`, `T = 0.5`. Reports the L2 (= M-norm) EOC tables and the semidiscrete entropy production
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
Reports the density-component L2 (= M-norm) EOC and the semidiscrete entropy production (≈ 0 = EC).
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
        push!(fd, dens(rows))
        println(io, text_table(rows; title = "FD-SBP order $p (density,ρv,E):", countname = "N_n",
                               varnames = ["rho", "rhov", "E"], production = prod))
        println(io)
    end
    write(joinpath(RESULTS, "euler1d_dw_fdsbp.tex"),
          latex_table(merge_rows(fd);
            caption = "Euler 1D density wave, EC flux differencing, periodic " *
                      "FD-SBP orders 2, 4, 6 (density-component \$L^2\$ error and EOC).",
            label = "tab:euler1d-dw-fdsbp", countname = "N_n",
            varnames = ["\\text{order 2}", "\\text{order 4}", "\\text{order 6}"]))

    # Multi-block FD-SBP (Mattsson-Almquist-van der Weide 2018), refine the block count, flux_ranocha
    mb = Vector{EOCRow}[]
    for (p, Nn) in ((4, 11), (6, 15))
        build(nb) = build_fdsbp_multiblock(equations, ic; flux = flux_ranocha, accuracy_order = p,
                                           nodes_per_block = Nn, cells = nb, xmin = xmin, xmax = xmax)
        rows = run_eoc(build, (4, 8, 16, 32); tspan = tspan, tol = 1e-13)
        prod = entropy_production(build(8)[1])
        push!(mb, dens(rows))
        println(io, text_table(rows; title = "FD-SBP multi-block interior order $p ($Nn nodes/block) (density,ρv,E):",
                               varnames = ["rho", "rhov", "E"], production = prod))
        println(io)
    end
    write(joinpath(RESULTS, "euler1d_dw_fdsbp_multiblock.tex"),
          latex_table(merge_rows(mb);
            caption = "Euler 1D density wave, EC flux differencing, " *
                      "multi-block FD-SBP operators of interior orders 4 and 6, refined in the " *
                      "number of blocks (density-component \$L^2\$ error and EOC).",
            label = "tab:euler1d-dw-fdsbp-multiblock",
            varnames = ["\\text{interior order 4}", "\\text{interior order 6}"]))

    # DGSEM k=1,2,3,4 (element-based class)
    dg = Vector{EOCRow}[]
    for k in degrees
        build(nc) = build_dgsem(equations, ic; flux = flux_ranocha, polydeg = k,
                                cells = nc, xmin = xmin, xmax = xmax)
        rows = run_eoc(build, cells; tspan = tspan, tol = 1e-13)
        prod = entropy_production(build(cells[2])[1])
        push!(dg, dens(rows))
        println(io, text_table(rows; title = "DGSEM k=$k (density,ρv,E):",
                               varnames = ["rho", "rhov", "E"], production = prod))
        println(io)
    end
    write(joinpath(RESULTS, "euler1d_dw_dgsem.tex"),
          latex_table(merge_rows(dg);
            caption = "Euler 1D density wave, EC flux differencing, " *
                      "DGSEM of degrees \$k = 1, 2, 3, 4\$ (density-component \$L^2\$ error and EOC).",
            label = "tab:euler1d-dw-dgsem",
            varnames = ["k=$k" for k in degrees]))

    # CGSEM k=1,2,3,4 (continuous-Galerkin member of the element-based class)
    cg = Vector{EOCRow}[]
    for k in degrees
        build(nc) = build_cgsem(equations, ic; flux = flux_ranocha, polydeg = k,
                                cells = nc, xmin = xmin, xmax = xmax)
        rows = run_eoc(build, cells; tspan = tspan, tol = 1e-13)
        prod = entropy_production(build(cells[2])[1])
        push!(cg, dens(rows))
        println(io, text_table(rows; title = "CGSEM k=$k (density,ρv,E):",
                               varnames = ["rho", "rhov", "E"], production = prod))
        println(io)
    end
    write(joinpath(RESULTS, "euler1d_dw_cgsem.tex"),
          latex_table(merge_rows(cg);
            caption = "Euler 1D density wave, EC flux differencing, " *
                      "CGSEM operators of degrees \$k = 1, 2, 3, 4\$ " *
                      "(density-component \$L^2\$ error and EOC).",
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
        rows = run_eoc(build, Ns; tspan = (0.0, 0.5), tol = 1e-13)
        prod = entropy_production(build_fdsbp(equations, icm; flux = flux_ranocha, accuracy_order = p,
                                              N = 64, xmin = 0.0, xmax = 2.0)[1])
        push!(nl, dens(rows))
        println(io, text_table(rows; title = "FD-SBP order $p, manufactured (density,ρv,E):",
                               countname = "N_n",
                               varnames = ["rho", "rhov", "E"], production = prod))
        println(io)
    end
    write(joinpath(RESULTS, "euler1d_manufactured.tex"),
          latex_table(merge_rows(nl);
            caption = "Euler 1D manufactured solution (nonlinear), EC flux differencing, periodic " *
                      "FD-SBP orders 2, 4, 6 (density-component \$L^2\$ error and EOC).",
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
elements. Reports the water-height L2 (= M-norm) EOC and the semidiscrete entropy production (≈ 0 =
EC). Writes `results/shallowwater_2d_{quad,tri}.tex` and `results/shallowwater.txt`.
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

    for (label, etype, cells) in (("DGSEM (Quad)", Quad(), (4, 8, 16)),
                                  ("triangular (Tri)", Tri(), (4, 8, 16)))
        height = Vector{EOCRow}[]
        for k in degrees
            build(nc) = build_sw(etype, k, nc; source_terms = src)
            rows = run_eoc(build, cells; tspan = (0.0, T_final), tol = 1e-10)
            prod = entropy_production(build_sw(etype, k, cells[2])[1])
            push!(height, [EOCRow(r.h, r.n, [r.l2[1]], [r.eoc[1]]) for r in rows])
            println(io, text_table(rows; title = "$label, k=$k (h, hu, hv, b):",
                                   varnames = ["h", "hu", "hv", "b"], production = prod))
            println(io)
        end
        tag = etype isa Tri ? "tri" : "quad"
        write(joinpath(RESULTS, "shallowwater_2d_$(tag).tex"),
              latex_table(merge_rows(height);
                caption = "Shallow water 2D, flat bathymetry, EC flux differencing, " *
                          "$label operators of degrees \$k = 2, 3, 4\$ " *
                          "(water-height \$L^2\$ error and EOC).",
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
multidimensional, non-tensor-product). Reports the density-component L2 (= M-norm) EOC and the
semidiscrete entropy production (≈ 0 = EC). Writes `results/euler2d_*.tex` and the text logs.
"""
function convergence_euler_2d()
    equations = CompressibleEulerEquations2D(1.4)
    ic  = initial_condition_convergence_test
    src = source_terms_convergence_test
    xmin, xmax = -1.0, 1.0
    tspan = (0.0, 0.4)
    tol = 1e-10
    cells = (4, 8, 16)              # element counts per direction (element-based operators)
    Ns = (8, 16, 32)                # nodes per direction (single periodic FD-SBP block)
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
        push!(dg, dens(rows))
        println(ioc, text_table(rows; title = "DGSEM k=$k (rho,ρu,ρv,E):",
                                varnames = ["rho", "rhou", "rhov", "E"], production = prod))
        println(ioc)
    end
    write(joinpath(RESULTS, "euler2d_cartesian_dgsem.tex"),
          latex_table(merge_rows(dg);
            caption = "Euler 2D manufactured solution, EC flux differencing, DGSEM of degrees " *
                      "\$k = 1, 2, 3, 4\$ on Cartesian \\texttt{Quad} elements (density \$L^2\$ error and EOC).",
            label = "tab:euler2d-dgsem", varnames = degree_names))

    # FD-SBP, orders 2/4/6
    fd = Vector{EOCRow}[]
    for p in orders
        build(N) = build_fdsbp(equations, ic; flux = flux_ranocha, accuracy_order = p, N = N,
                               xmin = xmin, xmax = xmax, ndims = 2, source_terms = src)
        rows = run_eoc(build, Ns; tspan = tspan, tol = tol)
        prod = entropy_production(build_fdsbp(equations, ic; flux = flux_ranocha, accuracy_order = p,
                                              N = Ns[2], xmin = xmin, xmax = xmax, ndims = 2)[1])
        push!(fd, dens(rows))
        println(ioc, text_table(rows; title = "FD-SBP order $p (rho,ρu,ρv,E):", countname = "N_n",
                                varnames = ["rho", "rhou", "rhov", "E"], production = prod))
        println(ioc)
    end
    write(joinpath(RESULTS, "euler2d_fdsbp.tex"),
          latex_table(merge_rows(fd);
            caption = "Euler 2D manufactured solution, EC flux differencing, tensor products of periodic " *
                      "FD-SBP operators of orders 2, 4, 6; density \$L^2\$ error and EOC.",
            label = "tab:euler2d-fdsbp", countname = "N_n", varnames = order_names))

    # CGSEM, degrees 1/2/3/4 (continuous-Galerkin tensor-product elements)
    cg = Vector{EOCRow}[]
    for k in degrees
        build(nc) = build_cgsem(equations, ic; flux = flux_ranocha, polydeg = k, cells = nc,
                                xmin = xmin, xmax = xmax, ndims = 2, source_terms = src)
        rows = run_eoc(build, cells; tspan = tspan, tol = tol)
        prod = entropy_production(build_cgsem(equations, ic; flux = flux_ranocha, polydeg = k,
                                              cells = cells[2], xmin = xmin, xmax = xmax, ndims = 2)[1])
        push!(cg, dens(rows))
        println(ioc, text_table(rows; title = "CGSEM k=$k (rho,ρu,ρv,E):",
                                varnames = ["rho", "rhou", "rhov", "E"], production = prod))
        println(ioc)
    end
    write(joinpath(RESULTS, "euler2d_cgsem.tex"),
          latex_table(merge_rows(cg);
            caption = "Euler 2D manufactured solution, EC flux differencing, tensor-product CGSEM " *
                      "operators of degrees \$k = 1, 2, 3, 4\$; density \$L^2\$ error and EOC.",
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
        push!(tri, dens(rows))
        println(iot, text_table(rows; title = "triangular SBP k=$k (rho,ρu,ρv,E):",
                                varnames = ["rho", "rhou", "rhov", "E"], production = prod))
        println(iot)
    end
    write(joinpath(RESULTS, "euler2d_triangles.txt"), String(take!(iot)))
    write(joinpath(RESULTS, "euler2d_triangles.tex"),
          latex_table(merge_rows(tri);
            caption = "Euler 2D manufactured solution, EC flux differencing on triangular (simplex) SBP " *
                      "elements of degrees \$k = 1, 2, 3, 4\$ (density \$L^2\$ error and EOC).",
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
        rows = run_eoc(build, (4, 8, 16); tspan = (0.0, 0.4), tol = 1e-10)
        push!(curved, dens(rows))
        println(io, text_table(rows; title = "DGSEM k=$k, curved grid (rho,ρu,ρv,E):",
                               varnames = ["rho", "rhou", "rhov", "E"],
                               production = entropy_production(build_curved(8; polydeg = k)[1])))
        println(io)
    end

    write(joinpath(RESULTS, "euler2d_curved.txt"), String(take!(io)))
    write(joinpath(RESULTS, "euler2d_curved.tex"),
          latex_table(merge_rows(curved);
            caption = "Euler 2D manufactured solution on a smoothly curved periodic grid, EC flux " *
                      "differencing, DGSEM of degrees \$k = 2, 3, 4\$ (density \$L^2\$ error and EOC).",
            label = "tab:euler2d-curved", varnames = ["k=$k" for k in degrees]))
    print(read(joinpath(RESULTS, "euler2d_curved.txt"), String))
    println("convergence_euler_2d_curved done")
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
    println("\nAll experiments complete; see results/*.tex and results/*.txt.")
    return nothing
end
