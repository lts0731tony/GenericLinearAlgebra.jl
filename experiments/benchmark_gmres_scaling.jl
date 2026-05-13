using LinearAlgebra
using SparseArrays
using Random
using Printf
using BenchmarkTools
using Plots

using GenericLinearAlgebra
using Krylov

# ============================================================
# Utilities
# ============================================================

function relres(A, x, b)
    return norm(b - A * x) / norm(b)
end

function summarize_trial(trial)
    m = median(trial)
    return (
        time_ms = m.time / 1e6,
        memory_kib = m.memory / 1024,
        allocs = m.allocs,
    )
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

# ============================================================
# Test problems
# ============================================================

function dense_diagonally_dominant_problem(T, n; seed=1234)
    Random.seed!(seed + n)

    A = T.(randn(n, n))
    A += T(n) * Matrix{T}(I, n, n)

    xtrue = T.(randn(n))
    b = A * xtrue

    return A, b, xtrue
end

function sparse_convection_diffusion_problem(T, n;
                                             diffusion=T(1),
                                             convection=T(0.3),
                                             reaction=T(1))
    lower = fill(-diffusion - convection, n - 1)
    diag  = fill(2diffusion + reaction, n)
    upper = fill(-diffusion + convection, n - 1)

    A = sparse(Tridiagonal(lower, diag, upper))

    xtrue = T.(sin.(range(0, 1, length=n)))
    b = A * xtrue

    return A, b, xtrue
end

# ============================================================
# One benchmark point
# ============================================================

function benchmark_one(A, b;
                       restart=30,
                       maxiter=300,
                       rtol=1e-8,
                       atol=1e-12,
                       samples=20)

    # Warm-up
    ours_result = GenericLinearAlgebra.gmres(
        A, b;
        restart=restart,
        maxiter=maxiter,
        rtol=rtol,
        atol=atol,
    )

    krylov_x, krylov_stats = Krylov.gmres(
        A, b;
        rtol=rtol,
        atol=atol,
        itmax=maxiter,
        memory=restart,
    )

    # Benchmark ours
    ours_trial = @benchmark GenericLinearAlgebra.gmres(
        $A, $b;
        restart=$restart,
        maxiter=$maxiter,
        rtol=$rtol,
        atol=$atol,
    ) samples=samples evals=1

    # Benchmark Krylov.jl
    krylov_trial = @benchmark Krylov.gmres(
        $A, $b;
        rtol=$rtol,
        atol=$atol,
        itmax=$maxiter,
        memory=$restart,
    ) samples=samples evals=1

    # Recompute representative results
    ours_result = GenericLinearAlgebra.gmres(
        A, b;
        restart=restart,
        maxiter=maxiter,
        rtol=rtol,
        atol=atol,
    )

    krylov_x, krylov_stats = Krylov.gmres(
        A, b;
        rtol=rtol,
        atol=atol,
        itmax=maxiter,
        memory=restart,
    )

    ours_summary = summarize_trial(ours_trial)
    krylov_summary = summarize_trial(krylov_trial)

    return (
        ours_time_ms = ours_summary.time_ms,
        ours_memory_kib = ours_summary.memory_kib,
        ours_allocs = ours_summary.allocs,
        ours_iters = ours_result.steps,
        ours_relres = relres(A, ours_result.x, b),
        ours_converged = ours_result.converged,

        krylov_time_ms = krylov_summary.time_ms,
        krylov_memory_kib = krylov_summary.memory_kib,
        krylov_allocs = krylov_summary.allocs,
        krylov_iters = krylov_iters(krylov_stats),
        krylov_relres = relres(A, krylov_x, b),
        krylov_converged = krylov_converged(krylov_stats),
    )
end

# ============================================================
# Scaling benchmark
# ============================================================

function run_scaling_benchmark(problem_name, problem_builder, ns;
                               restart=30,
                               maxiter=300,
                               rtol=1e-8,
                               atol=1e-12,
                               samples=20)

    println()
    println("="^100)
    println(problem_name)
    println("="^100)

    results = NamedTuple[]

    for n in ns
        println()
        println("n = $n")

        A, b, _ = problem_builder(Float64, n)

        r = benchmark_one(
            A, b;
            restart=restart,
            maxiter=maxiter,
            rtol=rtol,
            atol=atol,
            samples=samples,
        )

        push!(results, merge((n=n,), r))

        @printf("Ours      time = %8.3f ms   mem = %9.1f KiB   iters = %4s   relres = %.3e   conv = %s\n",
                r.ours_time_ms, r.ours_memory_kib, string(r.ours_iters), r.ours_relres, string(r.ours_converged))

        @printf("Krylov.jl time = %8.3f ms   mem = %9.1f KiB   iters = %4s   relres = %.3e   conv = %s\n",
                r.krylov_time_ms, r.krylov_memory_kib, string(r.krylov_iters), r.krylov_relres, string(r.krylov_converged))
    end

    return results
end

# ============================================================
# Plotting
# ============================================================

function plot_scaling(results, problem_label, filename_prefix)
    ns = [r.n for r in results]

    ours_iters = [r.ours_iters for r in results]
    krylov_iters = [r.krylov_iters for r in results]

    ours_time = [r.ours_time_ms for r in results]
    krylov_time = [r.krylov_time_ms for r in results]

    ours_memory = [r.ours_memory_kib for r in results]
    krylov_memory = [r.krylov_memory_kib for r in results]

    p_iters = plot(
        ns, ours_iters;
        marker=:circle,
        linewidth=2,
        label="Ours",
        xlabel="Matrix dimension n",
        ylabel="Iterations",
        title="$problem_label: iteration count",
    )
    plot!(p_iters, ns, krylov_iters; marker=:diamond, linewidth=2, label="Krylov.jl")
    savefig(p_iters, "experiments/$(filename_prefix)_iterations.png")

    p_time = plot(
        ns, ours_time;
        marker=:circle,
        linewidth=2,
        label="Ours",
        xlabel="Matrix dimension n",
        ylabel="Median runtime (ms)",
        title="$problem_label: CPU runtime",
        yscale=:log10,
    )
    plot!(p_time, ns, krylov_time; marker=:diamond, linewidth=2, label="Krylov.jl")
    savefig(p_time, "experiments/$(filename_prefix)_runtime.png")

    p_mem = plot(
        ns, ours_memory;
        marker=:circle,
        linewidth=2,
        label="Ours",
        xlabel="Matrix dimension n",
        ylabel="Median allocated memory (KiB)",
        title="$problem_label: memory allocation",
        yscale=:log10,
    )
    plot!(p_mem, ns, krylov_memory; marker=:diamond, linewidth=2, label="Krylov.jl")
    savefig(p_mem, "experiments/$(filename_prefix)_memory.png")

    println()
    println("Saved plots:")
    println("  experiments/$(filename_prefix)_iterations.png")
    println("  experiments/$(filename_prefix)_runtime.png")
    println("  experiments/$(filename_prefix)_memory.png")
end

# ============================================================
# Main
# ============================================================

function main()
    restart = 30
    maxiter = 500
    rtol = 1e-8
    atol = 1e-12
    samples = 200

    dense_ns = collect(10:10:1000)
    sparse_ns = collect(100:100:10000)

    dense_results = run_scaling_benchmark(
        "Dense diagonally dominant Float64",
        dense_diagonally_dominant_problem,
        dense_ns;
        restart=restart,
        maxiter=maxiter,
        rtol=rtol,
        atol=atol,
        samples=samples,
    )

    plot_scaling(
        dense_results,
        "Dense diagonally dominant",
        "dense_gmres",
    )

    sparse_results = run_scaling_benchmark(
        "Sparse nonsymmetric convection-diffusion-like Float64",
        sparse_convection_diffusion_problem,
        sparse_ns;
        restart=restart,
        maxiter=maxiter,
        rtol=rtol,
        atol=atol,
        samples=samples,
    )

    plot_scaling(
        sparse_results,
        "Sparse convection-diffusion-like",
        "sparse_gmres",
    )
end

main()