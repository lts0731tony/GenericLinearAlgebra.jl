using LinearAlgebra
using SparseArrays
using Random
using Printf
using BenchmarkTools

using GenericLinearAlgebra
using Krylov

# ----------------------------
# Utility functions
# ----------------------------

function relres(A, x, b)
    return norm(b - A * x) / norm(b)
end

function summarize_trial(t)
    return (
        time_ms = median(t).time / 1e6,
        allocs = median(t).allocs,
        memory_kb = median(t).memory / 1024,
    )
end

function print_result_row(name, bench, relres_value, steps_or_iter, converged)
    s = summarize_trial(bench)
    @printf("%-18s  time = %9.3f ms   allocs = %9d   memory = %10.1f KiB   relres = %.3e   steps = %-6s   conv = %s\n",
            name, s.time_ms, s.allocs, s.memory_kb, relres_value,
            string(steps_or_iter), string(converged))
end

function krylov_iters(stats)
    for field in (:niter, :iter, :itn, :iterations)
        if field in propertynames(stats)
            return getproperty(stats, field)
        end
    end
    return missing
end

function krylov_converged(stats)
    for field in (:solved, :converged, :consistent)
        if field in propertynames(stats)
            return getproperty(stats, field)
        end
    end
    return missing
end

# ----------------------------
# Problem 1: dense diagonally dominant nonsymmetric matrix
# ----------------------------

function dense_diagonally_dominant_problem(T, n; seed=1234)
    Random.seed!(seed)

    A = T.(randn(n, n))
    A += T(n) * Matrix{T}(I, n, n)

    xtrue = T.(randn(n))
    b = A * xtrue

    return A, b, xtrue
end

# ----------------------------
# Problem 2: sparse nonsymmetric convection-diffusion-like matrix
# ----------------------------

function convection_diffusion_1d_problem(T, n; diffusion=T(1), convection=T(0.3), reaction=T(1))
    # A simple nonsymmetric tridiagonal operator:
    #
    # lower = -diffusion - convection
    # diag  = 2diffusion + reaction
    # upper = -diffusion + convection
    #
    # This is not meant to be a full PDE benchmark, just a stable nonsymmetric sparse test.
    lower = fill(-diffusion - convection, n - 1)
    diag  = fill(2diffusion + reaction, n)
    upper = fill(-diffusion + convection, n - 1)

    A = Tridiagonal(lower, diag, upper)
    A = sparse(A)

    xtrue = T.(sin.(range(0, 1, length=n)))
    b = A * xtrue

    return A, b, xtrue
end

# ----------------------------
# One benchmark run
# ----------------------------

function run_benchmark_case(case_name, A, b;
                            restart=30,
                            maxiter=200,
                            rtol=1e-8,
                            atol=1e-12)

    println()
    println("="^100)
    println(case_name)
    println("size(A) = ", size(A), ", eltype(A) = ", eltype(A))
    println("restart = $restart, maxiter = $maxiter, rtol = $rtol, atol = $atol")
    println("-"^100)

    # Warm-up
    ours_result = GenericLinearAlgebra.gmres(A, b;
                                             restart=restart,
                                             maxiter=maxiter,
                                             rtol=rtol,
                                             atol=atol)

    krylov_x, krylov_stats = Krylov.gmres(A, b;
                                          rtol=rtol,
                                          atol=atol,
                                          itmax=maxiter,
                                          memory=restart)

    # Benchmark
    ours_bench = @benchmark GenericLinearAlgebra.gmres($A, $b;
                                                       restart=$restart,
                                                       maxiter=$maxiter,
                                                       rtol=$rtol,
                                                       atol=$atol)

    krylov_bench = @benchmark Krylov.gmres($A, $b;
                                           rtol=$rtol,
                                           atol=$atol,
                                           itmax=$maxiter,
                                           memory=$restart)

    # Recompute representative results for residual reporting
    ours_result = GenericLinearAlgebra.gmres(A, b;
                                             restart=restart,
                                             maxiter=maxiter,
                                             rtol=rtol,
                                             atol=atol)

    krylov_x, krylov_stats = Krylov.gmres(A, b;
                                          rtol=rtol,
                                          atol=atol,
                                          itmax=maxiter,
                                          memory=restart)

    ours_relres = relres(A, ours_result.x, b)
    krylov_relres = relres(A, krylov_x, b)

    print_result_row("Ours", ours_bench, ours_relres, ours_result.steps, ours_result.converged)
    print_result_row("Krylov.jl", krylov_bench, krylov_relres, krylov_iters(krylov_stats), krylov_converged(krylov_stats))

    println()
    println("Krylov.jl stats fields: ", propertynames(krylov_stats))
    println("Krylov.jl stats: ", krylov_stats)

    return nothing
end

# ----------------------------
# Main
# ----------------------------

function main()
    # Keep sizes moderate at first.
    # If everything works, try n = 100, 200 later.
    dense_n = 80
    sparse_n = 300

    restart = 30
    maxiter = 300
    rtol = 1e-8
    atol = 1e-12

    A_dense, b_dense, _ = dense_diagonally_dominant_problem(Float64, dense_n)
    run_benchmark_case("Dense diagonally dominant Float64", A_dense, b_dense;
                       restart=restart, maxiter=maxiter, rtol=rtol, atol=atol)

    A_sparse, b_sparse, _ = convection_diffusion_1d_problem(Float64, sparse_n)
    run_benchmark_case("Sparse nonsymmetric convection-diffusion-like Float64", A_sparse, b_sparse;
                       restart=restart, maxiter=maxiter, rtol=rtol, atol=atol)
end

main()