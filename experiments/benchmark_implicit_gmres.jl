using LinearAlgebra
using SparseArrays
using Printf
using BenchmarkTools
using Krylov
using GenericLinearAlgebra
using LinearSolve

function diffusion_problem(n, p)
    h = 1 / (n + 1)

    lower = fill(-1 / h^2, n - 1)
    diag  = fill(2 / h^2 + p, n)
    upper = fill(-1 / h^2, n - 1)

    A = sparse(Tridiagonal(lower, diag, upper))
    dA = sparse(I, n, n)

    b = ones(n)
    db = zeros(n)

    return A, dA, b, db
end

function relres(A, x, b)
    return norm(A * x - b) / norm(b)
end

function sens_relres(A, dx, rhs)
    denom = norm(rhs)
    denom == 0 && return norm(A * dx - rhs)
    return norm(A * dx - rhs) / denom
end

function ours_implicit_gmres(A, dA, b, db;
                             restart=30,
                             maxiter=500,
                             rtol=1e-8,
                             atol=1e-12)

    result = implicit_linear_solve_derivative(
        A, dA, b, db;
        solver=:gmres,
        restart=restart,
        maxiter=maxiter,
        rtol=rtol,
        atol=atol,
    )

    return result.x, result.dx
end

function linsolve_implicit_gmres(A, dA, b, db;
                                 rtol=1e-8,
                                 atol=1e-12,
                                 maxiters=2000)

    alg = KrylovJL_GMRES()

    prob_x = LinearProblem(A, b)
    sol_x = solve(prob_x, alg; reltol=rtol, abstol=atol, maxiters=maxiters)
    x = sol_x.u

    tangent_rhs = db - dA * x

    prob_dx = LinearProblem(A, tangent_rhs)
    sol_dx = solve(prob_dx, alg; reltol=rtol, abstol=atol, maxiters=maxiters)
    dx = sol_dx.u

    return x, dx
end

function summarize_trial(t)
    m = median(t)
    return (
        time_ms = m.time / 1e6,
        memory_kib = m.memory / 1024,
        allocs = m.allocs,
    )
end

function benchmark_one(n;
                       p=1.0,
                       restart=30,
                       maxiter=500,
                       rtol=1e-8,
                       atol=1e-12,
                       samples=20)

    A, dA, b, db = diffusion_problem(n, p)

    println()
    println("="^100)
    println("Implicit derivative with GMRES, n = $n")
    println("="^100)

    # Warm-up
    ours_x, ours_dx = ours_implicit_gmres(
        A, dA, b, db;
        restart=restart,
        maxiter=maxiter,
        rtol=rtol,
        atol=atol,
    )

    ls_x, ls_dx = linsolve_implicit_gmres(
        A, dA, b, db;
        rtol=rtol,
        atol=atol,
        maxiters=maxiter,
    )

    # Benchmark
    bench_ours = @benchmark ours_implicit_gmres(
        $A, $dA, $b, $db;
        restart=$restart,
        maxiter=$maxiter,
        rtol=$rtol,
        atol=$atol,
    ) samples=samples evals=1

    bench_ls = @benchmark linsolve_implicit_gmres(
        $A, $dA, $b, $db;
        rtol=$rtol,
        atol=$atol,
        maxiters=$maxiter,
    ) samples=samples evals=1

    # Recompute representative outputs
    ours_x, ours_dx = ours_implicit_gmres(
        A, dA, b, db;
        restart=restart,
        maxiter=maxiter,
        rtol=rtol,
        atol=atol,
    )

    ls_x, ls_dx = linsolve_implicit_gmres(
        A, dA, b, db;
        rtol=rtol,
        atol=atol,
        maxiters=maxiter,
    )

    ours_tangent_rhs = db - dA * ours_x
    ls_tangent_rhs = db - dA * ls_x

    so = summarize_trial(bench_ours)
    sl = summarize_trial(bench_ls)

    @printf("%-20s time = %9.3f ms   mem = %10.1f KiB   allocs = %8d   res = %.3e   sens_res = %.3e\n",
            "Ours GMRES",
            so.time_ms,
            so.memory_kib,
            so.allocs,
            relres(A, ours_x, b),
            sens_relres(A, ours_dx, ours_tangent_rhs))

    @printf("%-20s time = %9.3f ms   mem = %10.1f KiB   allocs = %8d   res = %.3e   sens_res = %.3e\n",
            "LinearSolve GMRES",
            sl.time_ms,
            sl.memory_kib,
            sl.allocs,
            relres(A, ls_x, b),
            sens_relres(A, ls_dx, ls_tangent_rhs))

    return nothing
end

function main()
    restart = 30
    maxiter = 2000
    rtol = 1e-8
    atol = 1e-12
    samples = 20

    for n in [100, 500, 1000, 2000, 5000]
        benchmark_one(
            n;
            restart=restart,
            maxiter=maxiter,
            rtol=rtol,
            atol=atol,
            samples=samples,
        )
    end
end

main()