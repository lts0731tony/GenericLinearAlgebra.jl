export ArnoldiDecomposition, arnoldi, arnoldi!
export KrylovSolverResult, fom, gmres
export qarnoldi, qgmres
export LinearSolveSensitivityResult, implicit_linear_solve_derivative

"""
    ArnoldiDecomposition(Q, H, beta, steps, happy_breakdown)

Stores the result of an Arnoldi decomposition.

If `steps = k`, then the Arnoldi relation is

    A * Q[:, 1:k] ≈ Q[:, 1:k+1] * H[1:k+1, 1:k].

Here `Q[:, 1:k]` is an orthonormal basis of the Krylov subspace
K_k(A, b), and `H[1:k+1, 1:k]` is the upper Hessenberg matrix.
"""
struct ArnoldiDecomposition{QT, HT, T}
    Q::QT
    H::HT
    beta::T
    steps::Int
    happy_breakdown::Bool
end

"""
    KrylovSolverResult(x, residual_norm, residual_history, steps, converged, happy_breakdown)

Stores the result of a Krylov subspace linear solver.
"""
struct KrylovSolverResult{XT, RT, T}
    x::XT
    residual_norm::T
    residual_history::RT
    steps::Int
    converged::Bool
    happy_breakdown::Bool
end

"""
    LinearSolveSensitivityResult(x, dx, residual_norm, sensitivity_residual_norm)

Stores the result of implicit differentiation through a parameter-dependent
linear system

    A(p) * x(p) = b(p).

Here `dx` represents the derivative of `x` with respect to the parameter.
"""
struct LinearSolveSensitivityResult{XT, DXT, T}
    x::XT
    dx::DXT
    residual_norm::T
    sensitivity_residual_norm::T
end

"""
    arnoldi!(Q, H, A, b, work, k; atol=..., rtol=...)

Compute `k` steps of the Arnoldi process in-place.

Inputs:
- `A`: square matrix
- `b`: starting vector
- `k`: number of Arnoldi steps

Preallocated storage:
- `Q`: should have size `(length(b), k+1)`
- `H`: should have size `(k+1, k)`
- `work`: should have length `length(b)`

On output, if `steps` steps were completed,

    A * Q[:, 1:steps] ≈ Q[:, 1:steps+1] * H[1:steps+1, 1:steps].

Returns an `ArnoldiDecomposition`.
"""
function arnoldi!(Q::AbstractMatrix,
                  H::AbstractMatrix,
                  A::AbstractMatrix,
                  b::AbstractVector,
                  work::AbstractVector,
                  k::Integer;
                  orthogonalization::Symbol = :mgs,
                  atol = zero(real(norm(b))),
                  rtol = sqrt(eps(real(float(norm(b))))))

    n = length(b)

    size(A, 1) == n || throw(DimensionMismatch("size(A, 1) must equal length(b)"))
    size(A, 2) == n || throw(DimensionMismatch("A must be square"))
    size(Q, 1) == n || throw(DimensionMismatch("size(Q, 1) must equal length(b)"))
    size(Q, 2) >= k + 1 || throw(DimensionMismatch("Q must have at least k+1 columns"))
    size(H, 1) >= k + 1 || throw(DimensionMismatch("H must have at least k+1 rows"))
    size(H, 2) >= k || throw(DimensionMismatch("H must have at least k columns"))
    length(work) == n || throw(DimensionMismatch("work must have length length(b)"))
    k >= 0 || throw(ArgumentError("k must be nonnegative"))
    k <= n || throw(ArgumentError("k must be at most length(b) in this basic implementation"))
    orthogonalization in (:mgs, :mgs2) || throw(ArgumentError("orthogonalization must be either :mgs or :mgs2"))


    beta = norm(b)

    if beta == 0
        throw(ArgumentError("starting vector b must be nonzero"))
    end

    # Clear the used part of H, since arnoldi! may be called with reused storage.
    fill!(view(H, 1:k+1, 1:k), zero(eltype(H)))

    # q₁ = b / ||b||
    copyto!(view(Q, :, 1), b)
    view(Q, :, 1) ./= beta

    happy_breakdown = false
    steps = 0

    for j in 1:k
        qj = view(Q, :, j)

        # work = A * q_j
        mul!(work, A, qj)

        # Modified Gram-Schmidt:
        # hᵢⱼ = qᵢ' * work
        # work = work - hᵢⱼ qᵢ
        for i in 1:j
            qi = view(Q, :, i)
            H[i, j] = dot(qi, work)
            axpy!(-H[i, j], qi, work)
        end

        # Optional reorthogonalization, also known as MGS2.
        if orthogonalization == :mgs2
            for i in 1:j
                qi = view(Q, :, i)
                dh = dot(qi, work)
                H[i, j] += dh
                axpy!(-dh, qi, work)
            end
        end

        H[j + 1, j] = norm(work)
        steps = j

        # Happy breakdown: no new Krylov direction is generated.
        if abs(H[j + 1, j]) <= atol + rtol * beta
            happy_breakdown = true
            break
        end

        # q_{j+1} = work / h_{j+1,j}
        copyto!(view(Q, :, j + 1), work)
        view(Q, :, j + 1) ./= H[j + 1, j]
    end

    return ArnoldiDecomposition(Q, H, beta, steps, happy_breakdown)
end



# arnoldi(A, b, k; kwargs...)
# Allocate storage and compute `k` steps of the Arnoldi process.



function arnoldi(A::AbstractMatrix,
                 b::AbstractVector,
                 k::Integer;
                 kwargs...)

    n = length(b)

    size(A, 1) == n || throw(DimensionMismatch("size(A, 1) must equal length(b)"))
    size(A, 2) == n || throw(DimensionMismatch("A must be square"))
    k >= 0 || throw(ArgumentError("k must be nonnegative"))
    k <= n || throw(ArgumentError("k must be at most length(b) in this basic implementation"))

    T = promote_type(eltype(A), eltype(b))

    Q = Matrix{T}(undef, n, k + 1)
    H = zeros(T, k + 1, k)
    work = Vector{T}(undef, n)

    return arnoldi!(Q, H, A, b, work, k; kwargs...)
end

function _initial_guess(A::AbstractMatrix, b::AbstractVector, x0)
    n = length(b)

    if x0 === nothing
        T = promote_type(eltype(A), eltype(b))
        return zeros(T, n)
    else
        length(x0) == n || throw(DimensionMismatch("x0 must have length length(b)"))
        return copy(x0)
    end
end

"""
    fom(A, b, k; x0=nothing, orthogonalization=:mgs2, kwargs...)

Compute `k` steps of the Full Orthogonalization Method for solving

    A * x = b.

The approximate solution has the form

    x_k = x0 + Q_k * y_k,

where `Q_k` is generated by Arnoldi applied to the initial residual
`r0 = b - A*x0`.

FOM chooses `y_k` by solving the projected system

    H_k * y_k = beta * e1.
"""
function fom(A::AbstractMatrix,
             b::AbstractVector,
             k::Integer;
             x0 = nothing,
             orthogonalization::Symbol = :mgs2,
             kwargs...)

    n = length(b)

    size(A, 1) == n || throw(DimensionMismatch("size(A, 1) must equal length(b)"))
    size(A, 2) == n || throw(DimensionMismatch("A must be square"))
    k >= 0 || throw(ArgumentError("k must be nonnegative"))
    k <= n || throw(ArgumentError("k must be at most length(b) in this basic implementation"))

    x_initial = _initial_guess(A, b, x0)

    r0 = b - A * x_initial
    beta = norm(r0)

    # If the initial guess already solves the system.
    if beta == 0
        residual_history = [beta]
        return KrylovSolverResult(x_initial, beta, residual_history, 0, true, true)
    end

    # If k = 0, return the initial guess.
    if k == 0
        residual_history = [beta]
        return KrylovSolverResult(x_initial, beta, residual_history, 0, false, false)
    end

    F = arnoldi(A, r0, k; orthogonalization=orthogonalization, kwargs...)

    m = F.steps
    Q = F.Q
    H = F.H

    Hm = H[1:m, 1:m]

    T = eltype(H)
    rhs = zeros(T, m)
    rhs[1] = F.beta

    y = Hm \ rhs

    x = x_initial + Q[:, 1:m] * y

    r = b - A * x
    residual_norm = norm(r)
    residual_history = [beta, residual_norm]

    converged = residual_norm == 0 || F.happy_breakdown

    return KrylovSolverResult(x, residual_norm, residual_history,
                              m, converged, F.happy_breakdown)
end

function _gmres_cycle(A::AbstractMatrix,
                      b::AbstractVector,
                      x_initial::AbstractVector,
                      k::Integer;
                      orthogonalization::Symbol = :mgs2,
                      kwargs...)

    r0 = b - A * x_initial
    beta = norm(r0)

    if beta == 0
        residual_history = [beta]
        return KrylovSolverResult(x_initial, beta, residual_history, 0, true, true)
    end

    F = arnoldi(A, r0, k; orthogonalization=orthogonalization, kwargs...)

    m = F.steps
    Q = F.Q
    H = F.H

    Hbar = H[1:m+1, 1:m]

    T = eltype(H)
    rhs = zeros(T, m + 1)
    rhs[1] = F.beta

    y = Hbar \ rhs

    x = x_initial + Q[:, 1:m] * y

    r = b - A * x
    residual_norm = norm(r)
    residual_history = [beta, residual_norm]

    converged = residual_norm == 0 || F.happy_breakdown

    return KrylovSolverResult(x, residual_norm, residual_history,
                              m, converged, F.happy_breakdown)
end

function _generate_givens(a::T, b::T) where {T}
    R = typeof(abs(one(T)))

    if iszero(b)
        return one(R), zero(T), a
    elseif iszero(a)
        return zero(R), one(T), b
    else
        rnorm = sqrt(abs2(a) + abs2(b))
        phase = a / abs(a)

        c = abs(a) / rnorm
        s = phase * conj(b) / rnorm
        r = phase * rnorm

        return c, s, r
    end
end

function _gmres_cycle_givens(A::AbstractMatrix,
                             b::AbstractVector,
                             x_initial::AbstractVector,
                             k::Integer;
                             threshold,
                             orthogonalization::Symbol = :mgs2,
                             breakdown_atol = sqrt(eps(real(float(norm(b))))))

    n = length(b)

    k >= 0 || throw(ArgumentError("k must be nonnegative"))
    k <= n || throw(ArgumentError("k must be at most length(b) in this basic implementation"))

    r0 = b - A * x_initial
    beta = norm(r0)

    if beta == 0
        residual_history = [beta]
        return KrylovSolverResult(x_initial, beta, residual_history,
                                  0, true, true)
    end

    if k == 0
        residual_history = [beta]
        return KrylovSolverResult(x_initial, beta, residual_history,
                                  0, beta <= threshold, false)
    end

    T = promote_type(eltype(A), eltype(b), eltype(x_initial))

    Q = Matrix{T}(undef, n, k + 1)
    H = zeros(T, k + 1, k)
    work = Vector{T}(undef, n)

    # q₁ = r₀ / ||r₀||
    Q[:, 1] .= r0 ./ beta

    R = typeof(abs(one(T)))
    cs = Vector{R}(undef, k)
    sn = Vector{T}(undef, k)

    g = zeros(T, k + 1)
    g[1] = T(beta)

    residual_history = [beta]

    happy_breakdown = false
    converged = false
    residual_norm = beta
    steps = 0

    orthogonalization in (:mgs, :mgs2) ||
        throw(ArgumentError("orthogonalization must be either :mgs or :mgs2"))

    for j in 1:k
        qj = view(Q, :, j)

        # work = A * q_j
        mul!(work, A, qj)

        # Modified Gram-Schmidt
        for i in 1:j
            qi = view(Q, :, i)
            H[i, j] = dot(qi, work)
            axpy!(-H[i, j], qi, work)
        end

        # Optional reorthogonalization
        if orthogonalization == :mgs2
            for i in 1:j
                qi = view(Q, :, i)
                dh = dot(qi, work)
                H[i, j] += dh
                axpy!(-dh, qi, work)
            end
        end

        hnext = norm(work)
        H[j + 1, j] = T(hnext)
        steps = j

        # Apply all previous Givens rotations to the new Hessenberg column.
        for i in 1:j-1
            hij = H[i, j]
            hip1j = H[i + 1, j]

            H[i, j]     = cs[i] * hij + sn[i] * hip1j
            H[i + 1, j] = -conj(sn[i]) * hij + cs[i] * hip1j
        end

        # Generate and apply the new Givens rotation.
        c, s, r = _generate_givens(H[j, j], H[j + 1, j])
        cs[j] = c
        sn[j] = s

        H[j, j] = r
        H[j + 1, j] = zero(T)

        # Apply the same rotation to g.
        gj = g[j]
        gjp1 = g[j + 1]

        g[j]     = c * gj + s * gjp1
        g[j + 1] = -conj(s) * gj + c * gjp1

        residual_norm = abs(g[j + 1])
        push!(residual_history, residual_norm)

        if residual_norm <= threshold
            converged = true
            break
        end

        if hnext <= breakdown_atol
            happy_breakdown = true
            break
        end

        Q[:, j + 1] .= work ./ hnext
    end

    # Solve the upper-triangular least-squares system.
    #Rsmall = LinearAlgebra.UpperTriangular(H[1:steps, 1:steps])
    #y = Rsmall \ g[1:steps]

    #x = x_initial + Q[:, 1:steps] * y
    Rsmall = UpperTriangular(view(H, 1:steps, 1:steps))
    y = Rsmall \ view(g, 1:steps)
    x = x_initial + view(Q, :, 1:steps) * y

    # Recompute true residual for reporting.
    true_residual_norm = norm(b - A * x)

    # Replace the last residual history entry by the true residual norm.
    residual_history[end] = true_residual_norm

    converged = converged || true_residual_norm <= threshold

    return KrylovSolverResult(x, true_residual_norm, residual_history,
                              steps, converged, happy_breakdown)
end

"""
    gmres(A, b, k; x0=nothing, orthogonalization=:mgs2, kwargs...)

Compute `k` steps of unrestarted GMRES for solving

    A * x = b.

The approximate solution has the form

    x_k = x0 + Q_k * y_k,

where `Q_k` is generated by Arnoldi applied to the initial residual
`r0 = b - A*x0`.

GMRES chooses `y_k` by solving the small least-squares problem

    minimize || beta * e1 - Hbar_k * y ||.
"""

function gmres(A::AbstractMatrix,
               b::AbstractVector,
               k::Integer;
               x0 = nothing,
               orthogonalization::Symbol = :mgs2,
               kwargs...)

    n = length(b)

    size(A, 1) == n || throw(DimensionMismatch("size(A, 1) must equal length(b)"))
    size(A, 2) == n || throw(DimensionMismatch("A must be square"))
    k >= 0 || throw(ArgumentError("k must be nonnegative"))
    k <= n || throw(ArgumentError("k must be at most length(b) in this basic implementation"))

    x_initial = _initial_guess(A, b, x0)

    if k == 0
        r0 = b - A * x_initial
        beta = norm(r0)
        residual_history = [beta]
        return KrylovSolverResult(x_initial, beta, residual_history,
                                  0, beta == 0, beta == 0)
    end

    return _gmres_cycle(A, b, x_initial, k;
                        orthogonalization=orthogonalization, kwargs...)
end

"""
    gmres(A, b; x0=nothing, restart=30, maxiter=100, atol=0, rtol=sqrt(eps(real(norm(b)))))

Compute restarted GMRES until the residual satisfies

    norm(b - A*x) <= atol + rtol * norm(b),

or until max total Arnoldi steps have been used.
"""
function gmres(A::AbstractMatrix,
               b::AbstractVector;
               x0 = nothing,
               restart::Integer = min(30, length(b)),
               maxiter::Integer = length(b),
               atol = zero(real(norm(b))),
               rtol = sqrt(eps(real(float(norm(b))))),
               orthogonalization::Symbol = :mgs2,
               kwargs...)

    n = length(b)

    size(A, 1) == n || throw(DimensionMismatch("size(A, 1) must equal length(b)"))
    size(A, 2) == n || throw(DimensionMismatch("A must be square"))
    restart > 0 || throw(ArgumentError("restart must be positive"))
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative"))

    x = _initial_guess(A, b, x0)

    bnorm = norm(b)
    r = b - A * x
    residual_norm = norm(r)

    threshold = atol + rtol * bnorm

    residual_history = [residual_norm]

    if residual_norm <= threshold
        return KrylovSolverResult(x, residual_norm, residual_history,
                                  0, true, true)
    end

    total_steps = 0
    happy_breakdown = false

    while total_steps < maxiter
        kcycle = min(restart, maxiter - total_steps, n)

        cycle_result = _gmres_cycle_givens(A, b, x, kcycle;
                                   threshold=threshold,
                                   orthogonalization=orthogonalization,
                                   kwargs...)

        x = cycle_result.x
        residual_norm = cycle_result.residual_norm
        total_steps += cycle_result.steps
        happy_breakdown = cycle_result.happy_breakdown

        append!(residual_history, cycle_result.residual_history[2:end])

        if residual_norm <= threshold
            return KrylovSolverResult(x, residual_norm, residual_history,
                                      total_steps, true, happy_breakdown)
        end

        if happy_breakdown
            break
        end
    end

    return KrylovSolverResult(x, residual_norm, residual_history,
                              total_steps, false, happy_breakdown)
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

function _qgmres_cycle(A::AbstractMatrix,
                       b::AbstractVector,
                       x_initial::AbstractVector,
                       k::Integer;
                       atol = sqrt(eps(Float64)))

    n = length(b)
    T = promote_type(eltype(A), eltype(b), eltype(x_initial))

    r0 = b - A * x_initial
    beta = norm(r0)

    if beta == 0
        residual_history = [beta]
        return KrylovSolverResult(x_initial, beta, residual_history,
                                  0, true, true)
    end

    if k == 0
        residual_history = [beta]
        return KrylovSolverResult(x_initial, beta, residual_history,
                                  0, false, false)
    end

    F = qarnoldi(A, r0, k; atol=atol)

    m = F.steps
    Q = F.Q
    H = F.H

    Hbar = H[1:m+1, 1:m]

    rhs = zeros(eltype(H), m + 1)
    rhs[1] = eltype(H)(F.beta)

    # Small projected quaternion least-squares problem.
    y = Hbar \ rhs

    x = x_initial + Q[:, 1:m] * y

    r = b - A * x
    residual_norm = norm(r)
    residual_history = [beta, residual_norm]

    converged = residual_norm <= atol || F.happy_breakdown

    return KrylovSolverResult(x, residual_norm, residual_history,
                              m, converged, F.happy_breakdown)
end

"""
    qgmres(A, b, k; atol=1e-12)

Compute `k` steps of a prototype quaternion GMRES method using `qarnoldi`.

This version uses the right-module quaternion Arnoldi process and then solves
the small quaternion least-squares problem

    min_y || beta * e1 - Hbar * y ||.

"""

function qgmres(A::AbstractMatrix, b::AbstractVector, k::Integer;
                x0 = nothing,
                atol = sqrt(eps(Float64)))

    n = length(b)

    size(A, 1) == n || throw(DimensionMismatch("size(A, 1) must equal length(b)"))
    size(A, 2) == n || throw(DimensionMismatch("A must be square"))
    k >= 0 || throw(ArgumentError("k must be nonnegative"))
    k <= n || throw(ArgumentError("k must be at most length(b) in this basic implementation"))

    T = promote_type(eltype(A), eltype(b))

    if x0 === nothing
        x_initial = zeros(T, n)
    else
        length(x0) == n || throw(DimensionMismatch("x0 must have length length(b)"))
        x_initial = T.(x0)
    end

    return _qgmres_cycle(A, b, x_initial, k; atol=atol)
end

"""
    qgmres(A, b; x0=nothing, restart=10, maxiter=100, atol=0.0, rtol=1e-8)

Compute restarted prototype QGMRES for a quaternion-valued linear system

    A * x = b.

The method uses the right-module quaternion Arnoldi process in each restart
cycle and stops when

    norm(b - A*x) <= atol + rtol * norm(b).

This is a prototype implementation for small to medium dense quaternion systems.
"""
function qgmres(A::AbstractMatrix,
                b::AbstractVector;
                x0 = nothing,
                restart::Integer = min(10, length(b)),
                maxiter::Integer = length(b),
                atol = 0.0,
                rtol = 1e-8)

    n = length(b)

    size(A, 1) == n || throw(DimensionMismatch("size(A, 1) must equal length(b)"))
    size(A, 2) == n || throw(DimensionMismatch("A must be square"))
    restart > 0 || throw(ArgumentError("restart must be positive"))
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative"))

    T = promote_type(eltype(A), eltype(b))

    if x0 === nothing
        x = zeros(T, n)
    else
        length(x0) == n || throw(DimensionMismatch("x0 must have length length(b)"))
        x = T.(x0)
    end

    bnorm = norm(b)
    r = b - A * x
    residual_norm = norm(r)

    threshold = atol + rtol * bnorm
    residual_history = [residual_norm]

    if residual_norm <= threshold
        return KrylovSolverResult(x, residual_norm, residual_history,
                                  0, true, true)
    end

    total_steps = 0
    happy_breakdown = false

    while total_steps < maxiter
        kcycle = min(restart, maxiter - total_steps, n)

        cycle_result = _qgmres_cycle(A, b, x, kcycle; atol=atol)

        x = cycle_result.x
        residual_norm = cycle_result.residual_norm
        total_steps += cycle_result.steps
        happy_breakdown = cycle_result.happy_breakdown

        push!(residual_history, residual_norm)

        if residual_norm <= threshold
            return KrylovSolverResult(x, residual_norm, residual_history,
                                      total_steps, true, happy_breakdown)
        end

        if happy_breakdown
            break
        end
    end

    return KrylovSolverResult(x, residual_norm, residual_history,
                              total_steps, false, happy_breakdown)
end

function _linear_solve_with_method(A::AbstractMatrix,
                                   b::AbstractVector,
                                   solver::Symbol;
                                   kwargs...)
    if solver === :direct
        return A \ b
    elseif solver === :gmres
        return gmres(A, b; kwargs...).x
    else
        throw(ArgumentError("solver must be either :direct or :gmres"))
    end
end

"""
    implicit_linear_solve_derivative(A, dA, b, db; solver=:direct, kwargs...)

Compute the derivative of the solution of a parameter-dependent linear system

    A(p) * x(p) = b(p)

given `A = A(p)`, `dA = dA/dp`, `b = b(p)`, and `db = db/dp`.

Differentiating the linear system gives

    A * dx = db - dA * x.

This function first solves

    A * x = b,

then solves the tangent linear system

    A * dx = db - dA * x.

Keyword arguments:
- `solver=:direct`: use `A \\ b`
- `solver=:gmres`: use the package's tolerance-based GMRES solver
- additional keyword arguments are passed to GMRES when `solver=:gmres`

Returns a `LinearSolveSensitivityResult`.
"""
function implicit_linear_solve_derivative(A::AbstractMatrix,
                                          dA::AbstractMatrix,
                                          b::AbstractVector,
                                          db::AbstractVector;
                                          solver::Symbol = :direct,
                                          kwargs...)

    n = length(b)

    size(A, 1) == n || throw(DimensionMismatch("size(A, 1) must equal length(b)"))
    size(A, 2) == n || throw(DimensionMismatch("A must be square"))
    size(dA, 1) == n || throw(DimensionMismatch("size(dA, 1) must equal length(b)"))
    size(dA, 2) == n || throw(DimensionMismatch("dA must be square and the same size as A"))
    length(db) == n || throw(DimensionMismatch("db must have length length(b)"))

    x = _linear_solve_with_method(A, b, solver; kwargs...)

    tangent_rhs = db - dA * x
    dx = _linear_solve_with_method(A, tangent_rhs, solver; kwargs...)

    residual_norm = norm(A * x - b)
    sensitivity_residual_norm = norm(A * dx - tangent_rhs)

    return LinearSolveSensitivityResult(x, dx, residual_norm, sensitivity_residual_norm)
end