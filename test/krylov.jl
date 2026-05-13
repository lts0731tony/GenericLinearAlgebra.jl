using Test
using LinearAlgebra
using GenericLinearAlgebra
using DoubleFloats
using Random
using Quaternions

const RTOL64 = 1e-12
const ATOL64 = 1e-12

function test_orthonormal(Q; atol=ATOL64, rtol=RTOL64)
    @test isapprox(Q' * Q, I; atol=atol, rtol=rtol)
end

function test_arnoldi_relation(A, Q, H, k; atol=ATOL64, rtol=RTOL64)
    Qk = Q[:, 1:k]
    Qkp1 = Q[:, 1:k+1]
    Hbar = H[1:k+1, 1:k]

    @test isapprox(A * Qk, Qkp1 * Hbar; atol=atol, rtol=rtol)
end

function test_residual(A, x, b; atol=ATOL64, rtol=RTOL64)
    @test isapprox(norm(A * x - b), zero(real(norm(b))); atol=atol, rtol=rtol)
end

@testset "Arnoldi decomposition" begin
    A = [4.0 1.0 0.0;
         1.0 3.0 1.0;
         0.0 1.0 2.0]

    b = [1.0, 2.0, 3.0]
    k = 2

    F = arnoldi(A, b, k)

    Q = F.Q
    H = F.H

    test_orthonormal(Q[:, 1:k])
    test_arnoldi_relation(A, Q, H, k)

    @test isapprox(F.beta, norm(b); atol=ATOL64, rtol=RTOL64)
    @test F.steps == k
end

@testset "Arnoldi with BigFloat" begin
    A = BigFloat[4 1 0;
                 1 3 1;
                 0 1 2]

    b = BigFloat[1, 2, 3]
    k = 2

    F = arnoldi(A, b, k)

    Q = F.Q
    H = F.H

    tol = BigFloat("1e-40")

    @test norm(Q[:, 1:k]' * Q[:, 1:k] - I) < tol
    @test norm(A * Q[:, 1:k] - Q[:, 1:k+1] * H[1:k+1, 1:k]) < tol
end

@testset "Arnoldi with ComplexF64" begin
    A = ComplexF64[2 1+im 0;
                   0 3    1-im;
                   1 0    4]

    b = ComplexF64[1+im, 2-im, 1]

    k = 2

    F = arnoldi(A, b, k)

    Q = F.Q
    H = F.H

    test_orthonormal(Q[:, 1:k])
    test_arnoldi_relation(A, Q, H, k)
end

@testset "In-place Arnoldi decomposition" begin
    A = [4.0 1.0 0.0;
         1.0 3.0 1.0;
         0.0 1.0 2.0]

    b = [1.0, 2.0, 3.0]
    k = 2

    Q = Matrix{Float64}(undef, length(b), k + 1)
    H = zeros(Float64, k + 1, k)
    work = Vector{Float64}(undef, length(b))

    F = arnoldi!(Q, H, A, b, work, k)

    test_orthonormal(F.Q[:, 1:k])
    test_arnoldi_relation(A, F.Q, F.H, k)

    @test F.steps == k
    @test F.Q === Q
    @test F.H === H
end

@testset "Arnoldi with MGS2 reorthogonalization" begin
    A = [4.0 1.0 0.0;
         1.0 3.0 1.0;
         0.0 1.0 2.0]

    b = [1.0, 2.0, 3.0]
    k = 2

    F = arnoldi(A, b, k; orthogonalization=:mgs2)

    test_orthonormal(F.Q[:, 1:k])
    test_arnoldi_relation(A, F.Q, F.H, k)

    @test F.steps == k
end

@testset "Arnoldi invalid orthogonalization option" begin
    A = [1.0 0.0; 0.0 2.0]
    b = [1.0, 1.0]

    @test_throws ArgumentError arnoldi(A, b, 1; orthogonalization=:bad)
end

@testset "FOM solver" begin
    A = [4.0 1.0 0.0;
         1.0 3.0 1.0;
         0.0 1.0 2.0]

    b = [1.0, 2.0, 3.0]

    result = fom(A, b, 3)

    @test isapprox(result.x, A \ b; atol=ATOL64, rtol=RTOL64)
    test_residual(A, result.x, b)
    @test result.steps <= 3
end

@testset "GMRES solver" begin
    A = [4.0 1.0 0.0;
         1.0 3.0 1.0;
         0.0 1.0 2.0]

    b = [1.0, 2.0, 3.0]

    result = gmres(A, b, 3)

    @test isapprox(result.x, A \ b; atol=ATOL64, rtol=RTOL64)
    test_residual(A, result.x, b)
    @test result.steps <= 3
end

@testset "FOM and GMRES with initial guess" begin
    A = [3.0 1.0;
         1.0 2.0]

    b = [1.0, 4.0]
    x0 = [0.5, -0.5]

    rfom = fom(A, b, 2; x0=x0)
    rgmres = gmres(A, b, 2; x0=x0)

    x_exact = A \ b

    @test isapprox(rfom.x, x_exact; atol=ATOL64, rtol=RTOL64)
    @test isapprox(rgmres.x, x_exact; atol=ATOL64, rtol=RTOL64)

    test_residual(A, rfom.x, b)
    test_residual(A, rgmres.x, b)
end

@testset "FOM and GMRES with BigFloat" begin
    A = BigFloat[4 1 0;
                 1 3 1;
                 0 1 2]

    b = BigFloat[1, 2, 3]
    k = 3

    rfom = fom(A, b, k)
    rgmres = gmres(A, b, k)

    x_exact = A \ b
    tol = BigFloat("1e-35")

    @test norm(rfom.x - x_exact) < tol
    @test norm(rgmres.x - x_exact) < tol
    @test norm(A * rfom.x - b) < tol
    @test norm(A * rgmres.x - b) < tol
end

@testset "FOM and GMRES with ComplexF64" begin
    A = ComplexF64[2 1+im 0;
                   0 3    1-im;
                   1 0    4]

    b = ComplexF64[1+im, 2-im, 1]

    k = 3

    rfom = fom(A, b, k)
    rgmres = gmres(A, b, k)

    x_exact = A \ b

    @test isapprox(rfom.x, x_exact; atol=ATOL64, rtol=RTOL64)
    @test isapprox(rgmres.x, x_exact; atol=ATOL64, rtol=RTOL64)

    test_residual(A, rfom.x, b)
    test_residual(A, rgmres.x, b)
end

@testset "FOM and GMRES with Double64" begin
    A = Double64[4 1 0;
                 1 3 1;
                 0 1 2]

    b = Double64[1, 2, 3]
    k = 3

    rfom = fom(A, b, k)
    rgmres = gmres(A, b, k)

    x_exact = A \ b

    tol = Double64("1e-25")

    @test norm(rfom.x - x_exact) < tol
    @test norm(rgmres.x - x_exact) < tol
    @test norm(A * rfom.x - b) < tol
    @test norm(A * rgmres.x - b) < tol
end

@testset "Tolerance-based GMRES solver" begin
    A = [4.0 1.0 0.0;
         1.0 3.0 1.0;
         0.0 1.0 2.0]

    b = [1.0, 2.0, 3.0]

    result = gmres(A, b; restart=3, maxiter=3, rtol=1e-10, atol=1e-12)

    @test result.converged
    @test result.steps <= 3
    test_residual(A, result.x, b; atol=1e-10, rtol=1e-10)
end

@testset "Restarted GMRES reduces residual" begin
    A = [4.0 1.0 0.0;
         1.0 3.0 1.0;
         0.0 1.0 2.0]

    b = [1.0, 2.0, 3.0]

    result = gmres(A, b; restart=2, maxiter=10, rtol=1e-10, atol=1e-12)

    @test result.steps <= 10
    @test result.residual_norm < norm(b)
    @test length(result.residual_history) >= 2
end

@testset "Restarted GMRES with initial guess" begin
    A = [3.0 1.0;
         1.0 2.0]

    b = [1.0, 4.0]
    x0 = [0.5, -0.5]

    result = gmres(A, b; x0=x0, restart=2, maxiter=10, rtol=1e-10, atol=1e-12)

    @test result.converged
    test_residual(A, result.x, b; atol=1e-10, rtol=1e-10)
end

@testset "Restarted GMRES with initial guess reduces residual" begin
    A = [4.0 1.0 0.0;
         1.0 3.0 1.0;
         0.0 1.0 2.0]

    b = [1.0, 2.0, 3.0]
    x0 = [0.5, -0.5, 0.25]

    r0norm = norm(b - A * x0)

    result = gmres(A, b; x0=x0, restart=2, maxiter=10, rtol=1e-10, atol=1e-12)

    @test result.steps <= 10
    @test result.residual_norm < r0norm
end

@testset "Tolerance-based GMRES on medium dense matrix" begin
    Random.seed!(1234)

    n = 20
    A = randn(n, n)
    A += n * I

    x_true = randn(n)
    b = A * x_true

    result = gmres(A, b; restart=n, maxiter=n, rtol=1e-10, atol=1e-12)

    @test result.converged
    @test result.steps <= n
    @test isapprox(result.x, x_true; atol=1e-8, rtol=1e-8)
    test_residual(A, result.x, b; atol=1e-8, rtol=1e-8)
end

@testset "Restarted GMRES reduces residual on medium dense matrix" begin
    Random.seed!(5678)

    n = 20
    A = randn(n, n)
    A += n * I

    b = randn(n)

    result = gmres(A, b; restart=5, maxiter=30, rtol=1e-10, atol=1e-12)

    @test result.steps <= 30
    @test result.residual_norm < norm(b)
    @test length(result.residual_history) >= 2
end

@testset "Fixed-step GMRES on medium dense matrix" begin
    Random.seed!(2468)

    n = 20
    A = randn(n, n)
    A += n * I

    b = randn(n)
    k = 10

    result = gmres(A, b, k)

    @test result.steps == k
    @test result.residual_norm < norm(b)
end

"""
    qarnoldi(A, b, k; atol=1e-12)

Compute `k` steps of a right-module quaternion Arnoldi process.

This is intended for quaternion-valued matrices and vectors. The projection step
uses right scalar multiplication,

    w <- w - q_i * h_ij,

rather than the commutative BLAS-style update

    w <- w - h_ij * q_i.

If `steps = m`, the quaternion Arnoldi relation is

    A * Q[:, 1:m] ≈ Q[:, 1:m+1] * H[1:m+1, 1:m].
"""
function qarnoldi(A::AbstractMatrix, b::AbstractVector, k::Integer;
                  atol = sqrt(eps(Float64)))

    n = length(b)

    size(A, 1) == n || throw(DimensionMismatch("size(A, 1) must equal length(b)"))
    size(A, 2) == n || throw(DimensionMismatch("A must be square"))
    k >= 0 || throw(ArgumentError("k must be nonnegative"))
    k <= n || throw(ArgumentError("k must be at most length(b) in this basic implementation"))

    beta = norm(b)

    beta == 0 && throw(ArgumentError("starting vector b must be nonzero"))

    T = promote_type(eltype(A), eltype(b))

    Q = Matrix{T}(undef, n, k + 1)
    H = zeros(T, k + 1, k)

    Q[:, 1] .= b ./ beta

    happy_breakdown = false
    steps = 0

    for j in 1:k
        work = A * view(Q, :, j)

        for i in 1:j
            qi = view(Q, :, i)

            # Quaternion inner product h_ij = q_i^* work.
            H[i, j] = dot(qi, work)

            # Right-module projection:
            # work <- work - q_i * h_ij.
            #
            # Do NOT use axpy!(-H[i,j], qi, work), because axpy! would compute
            # work <- work - h_ij * q_i, which has the wrong order for quaternions.
            hij = H[i, j]
            for ℓ in eachindex(work)
                work[ℓ] -= qi[ℓ] * hij
            end
        end

        hnext = norm(work)
        H[j + 1, j] = hnext
        steps = j

        if hnext <= atol
            happy_breakdown = true
            break
        end

        Q[:, j + 1] .= work ./ hnext
    end

    return ArnoldiDecomposition(Q, H, beta, steps, happy_breakdown)
end

@testset "Quaternion Arnoldi decomposition" begin
    T = Quaternion{Float64}

    A = T[
        Quaternion(2.0, 0.0, 0.0, 0.0)  Quaternion(0.0, 1.0, 0.0, 0.0);
        Quaternion(0.0, 0.0, 1.0, 0.0)  Quaternion(3.0, 0.0, 0.0, 0.0)
    ]

    b = T[
        Quaternion(1.0, 0.0, 0.0, 0.0),
        Quaternion(0.0, 1.0, 0.0, 0.0)
    ]

    k = 1

    F = qarnoldi(A, b, k)

    Q = F.Q
    H = F.H

    Qk = Q[:, 1:k]
    Qkp1 = Q[:, 1:k+1]
    Hbar = H[1:k+1, 1:k]

    @test isapprox(Qk' * Qk, Matrix{T}(I, k, k); atol=1e-10, rtol=1e-10)
    @test isapprox(A * Qk, Qkp1 * Hbar; atol=1e-10, rtol=1e-10)
    @test F.steps == k
end

@testset "Quaternion GMRES prototype" begin
    T = Quaternion{Float64}

    A = T[
        Quaternion(2.0, 0.0, 0.0, 0.0)  Quaternion(0.0, 1.0, 0.0, 0.0);
        Quaternion(0.0, 0.0, 1.0, 0.0)  Quaternion(3.0, 0.0, 0.0, 0.0)
    ]

    x_true = T[
        Quaternion(1.0, 0.0, 0.0, 0.0),
        Quaternion(0.0, 1.0, 0.0, 0.0)
    ]

    b = A * x_true

    result = qgmres(A, b, 2)

    @test result.steps <= 2
    @test isapprox(A * result.x, b; atol=1e-10, rtol=1e-10)
    @test isapprox(result.x, x_true; atol=1e-10, rtol=1e-10)
end

@testset "Quaternion GMRES reduces residual" begin
    T = Quaternion{Float64}

    A = T[
        Quaternion(4.0, 0.0, 0.0, 0.0)  Quaternion(0.0, 1.0, 0.0, 0.0)  Quaternion(0.0, 0.0, 1.0, 0.0);
        Quaternion(0.0, 0.0, 0.0, 1.0)  Quaternion(3.0, 0.0, 0.0, 0.0)  Quaternion(0.5, 0.0, 0.0, 0.0);
        Quaternion(0.0, 1.0, 1.0, 0.0)  Quaternion(0.0, 0.0, 0.0, 1.0)  Quaternion(2.0, 0.0, 0.0, 0.0)
    ]

    b = T[
        Quaternion(1.0, 0.0, 0.0, 0.0),
        Quaternion(0.0, 1.0, 0.0, 0.0),
        Quaternion(0.0, 0.0, 1.0, 0.0)
    ]

    initial_residual = norm(b)

    result = qgmres(A, b, 2)

    @test result.steps <= 2
    @test result.residual_norm < initial_residual
end

@testset "Tolerance-based Quaternion GMRES solver" begin
    T = Quaternion{Float64}

    A = T[
        Quaternion(2.0, 0.0, 0.0, 0.0)  Quaternion(0.0, 1.0, 0.0, 0.0);
        Quaternion(0.0, 0.0, 1.0, 0.0)  Quaternion(3.0, 0.0, 0.0, 0.0)
    ]

    x_true = T[
        Quaternion(1.0, 0.0, 0.0, 0.0),
        Quaternion(0.0, 1.0, 0.0, 0.0)
    ]

    b = A * x_true

    result = qgmres(A, b; restart=2, maxiter=2, rtol=1e-10, atol=1e-12)

    @test result.converged
    @test result.steps <= 2
    @test isapprox(A * result.x, b; atol=1e-10, rtol=1e-10)
    @test isapprox(result.x, x_true; atol=1e-10, rtol=1e-10)
end

@testset "Restarted Quaternion GMRES reduces residual" begin
    T = Quaternion{Float64}

    A = T[
        Quaternion(4.0, 0.0, 0.0, 0.0)  Quaternion(0.05, 0.02, 0.00, 0.01)  Quaternion(0.02, 0.00, 0.01, 0.00);
        Quaternion(0.01, 0.00, 0.03, 0.00)  Quaternion(3.0, 0.0, 0.0, 0.0)  Quaternion(0.04, 0.01, 0.00, 0.02);
        Quaternion(0.02, 0.01, 0.00, 0.01)  Quaternion(0.01, 0.00, 0.02, 0.00)  Quaternion(2.5, 0.0, 0.0, 0.0)
    ]

    b = T[
        Quaternion(1.0, 0.0, 0.0, 0.0),
        Quaternion(0.0, 1.0, 0.0, 0.0),
        Quaternion(0.0, 0.0, 1.0, 0.0)
    ]

    initial_residual = norm(b)

    result = qgmres(A, b; restart=2, maxiter=10, rtol=1e-10, atol=1e-12)

    @test result.steps <= 10
    @test result.residual_norm < initial_residual
    @test length(result.residual_history) >= 2
end

@testset "Quaternion GMRES with initial guess" begin
    T = Quaternion{Float64}

    A = T[
        Quaternion(2.0, 0.0, 0.0, 0.0)  Quaternion(0.0, 1.0, 0.0, 0.0);
        Quaternion(0.0, 0.0, 1.0, 0.0)  Quaternion(3.0, 0.0, 0.0, 0.0)
    ]

    x_true = T[
        Quaternion(1.0, 0.0, 0.0, 0.0),
        Quaternion(0.0, 1.0, 0.0, 0.0)
    ]

    b = A * x_true

    x0 = T[
        Quaternion(0.5, 0.0, 0.0, 0.0),
        Quaternion(0.0, 0.5, 0.0, 0.0)
    ]

    result = qgmres(A, b; x0=x0, restart=2, maxiter=2, rtol=1e-10, atol=1e-12)

    @test result.converged
    @test isapprox(A * result.x, b; atol=1e-10, rtol=1e-10)
end

@testset "Implicit linear solve derivative" begin
    A = [2.0 0.0;
         0.0 3.0]

    dA = [1.0 0.0;
          0.0 1.0]

    b = [1.0, 1.0]
    db = [0.0, 0.0]

    result = implicit_linear_solve_derivative(A, dA, b, db)

    x_exact = [1 / 2, 1 / 3]
    dx_exact = [-1 / 4, -1 / 9]

    @test isapprox(result.x, x_exact; atol=ATOL64, rtol=RTOL64)
    @test isapprox(result.dx, dx_exact; atol=ATOL64, rtol=RTOL64)
    @test result.residual_norm <= 1e-12
    @test result.sensitivity_residual_norm <= 1e-12
end

@testset "Implicit linear solve derivative with GMRES" begin
    A = [2.0 0.0;
         0.0 3.0]

    dA = [1.0 0.0;
          0.0 1.0]

    b = [1.0, 1.0]
    db = [0.0, 0.0]

    result = implicit_linear_solve_derivative(
        A, dA, b, db;
        solver=:gmres,
        restart=2,
        maxiter=10,
        rtol=1e-12,
        atol=1e-12,
    )

    x_exact = [1 / 2, 1 / 3]
    dx_exact = [-1 / 4, -1 / 9]

    @test isapprox(result.x, x_exact; atol=1e-10, rtol=1e-10)
    @test isapprox(result.dx, dx_exact; atol=1e-10, rtol=1e-10)
    @test result.residual_norm <= 1e-10
    @test result.sensitivity_residual_norm <= 1e-10
end
