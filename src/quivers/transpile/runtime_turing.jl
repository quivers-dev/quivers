using Distributions
using Random

struct HalfStudentT{T<:Real} <: Distributions.ContinuousUnivariateDistribution
    df::T
    scale::T
end

HalfStudentT(df::Real, scale::Real) = HalfStudentT(promote(df, scale)...)

Distributions.minimum(::HalfStudentT) = 0.0

Distributions.maximum(::HalfStudentT{T}) where {T} = T(Inf)

Distributions.insupport(::HalfStudentT, x::Real) = x >= 0

function Distributions.logpdf(d::HalfStudentT, x::Real)
    if x < 0
        return -Inf
    end
    return Distributions.logpdf(Distributions.TDist(d.df), x / d.scale) - log(d.scale) + log(2)
end

function Distributions.rand(rng::Random.AbstractRNG, d::HalfStudentT)
    return abs(rand(rng, Distributions.TDist(d.df))) * d.scale
end

struct ContinuousBernoulli{T<:Real} <: Distributions.ContinuousUnivariateDistribution
    probs::T
end

ContinuousBernoulli(probs::Real) = ContinuousBernoulli{typeof(float(probs))}(float(probs))

Distributions.minimum(::ContinuousBernoulli) = 0.0

Distributions.maximum(::ContinuousBernoulli) = 1.0

Distributions.insupport(::ContinuousBernoulli, x::Real) = 0 <= x <= 1

function _continuous_bernoulli_log_norm(probs::Real)
    if abs(probs - 0.5) < 1e-4
        delta = probs - 0.5
        return log(2) + 2 * delta^2 + (4 / 3) * delta^4
    end
    return log(abs(2 * atanh(1 - 2 * probs))) - log(abs(1 - 2 * probs))
end

function Distributions.logpdf(d::ContinuousBernoulli, x::Real)
    if x < 0 || x > 1
        return -Inf
    end
    return x * log(d.probs) + (1 - x) * log1p(-d.probs) + _continuous_bernoulli_log_norm(d.probs)
end

function Distributions.rand(rng::Random.AbstractRNG, d::ContinuousBernoulli)
    u = rand(rng)
    p = d.probs
    if abs(p - 0.5) < 1e-4
        return u
    end
    return log1p((2 * p - 1) * u / (1 - p)) / log(p / (1 - p))
end

using LinearAlgebra

# The squared-exponential covariance of a Gaussian process over its
# input locations: one real per location, or one row of features per
# location, `amplitude^2 exp(-|x_i - x_j|^2 / (2 length_scale^2))` plus
# `jitter` on the diagonal.
_qvr_gp_locations(x::AbstractVector) = reshape(x, :, 1)
_qvr_gp_locations(x::AbstractMatrix) = x
_qvr_gp_locations(x::AbstractVector{<:AbstractVector}) = permutedims(reduce(hcat, x))

function _qvr_rbf_kernel(x::AbstractArray, length_scale::Real, amplitude::Real, jitter::Real)
    X = _qvr_gp_locations(x)
    n = size(X, 1)
    K = [amplitude^2 * exp(-0.5 * sum(abs2, view(X, i, :) .- view(X, j, :)) / length_scale^2) for i in 1:n, j in 1:n]
    return K + jitter * I
end

# A QVR Categorical draws class codes counting from zero, and
# Distributions.jl's `Categorical` counts from one. The zero-based
# family is the same distribution over the support `0:K-1`, so an
# observed code and a drawn class are scored and returned as QVR
# codes, and a subscript reads them one higher.
qvr_categorical(probs::AbstractVector) =
    Distributions.DiscreteNonParametric(0:(length(probs) - 1), collect(probs))

# One probability vector per observation, whether the table is a
# matrix (one row each) or already a vector of vectors.
qvr_rows(table::AbstractMatrix) = eachrow(table)
qvr_rows(table::AbstractVector) = table

function _qvr_log_probability(x)
    x isa Real && !(x isa Bool) && isfinite(x) && 0 <= x <= 1 || error("log_probability requires a finite real in [0,1]")
    return iszero(x) ? -Inf : log(x)
end
function _qvr_log1mexp(x)
    x isa Real && !(x isa Bool) && !isnan(x) && x <= 0 || error("log1mexp requires a nonpositive real")
    return iszero(x) ? -Inf : x > -log(2.0) ? log(-expm1(x)) : log1p(-exp(x))
end
function _qvr_log_ndtr(x)
    x isa Real && !(x isa Bool) && !isnan(x) || error("log_ndtr requires a real other than NaN")
    x == Inf && return zero(x)
    x == -Inf && return -Inf
    if abs(x) > 2.5
        magnitude = abs(x)
        denominator = magnitude
        for k in 96:-1:1
            denominator = magnitude + k / denominator
        end
        tail = -0.5 * magnitude * magnitude - 0.9189385332046727 - log(denominator)
        return x < 0 ? tail : log1p(-exp(tail))
    end
    return log(0.5 * (1 + Distributions.SpecialFunctions.erf(x / sqrt(2.0))))
end

function _qvr_positive_parameter(x)
    x isa Real && !(x isa Bool) && isfinite(x) && x > 0 || error("positive_parameter requires a finite strictly positive real")
    return x
end


function _qvr_observation_status(x)
    x isa Integer && !(x isa Bool) && -1 <= x <= 2 || error("observation_status requires integer codes -1, 0, 1, or 2")
    return x
end

function _qvr_finite_position(x, lower, upper)
    x isa Integer && !(x isa Bool) && lower <= x <= upper || error("an input holds a value that is not a position of its type")
    return x
end

function _qvr_interval_upper(lower, upper)
    lower isa Real && !(lower isa Bool) && upper isa Real && !(upper isa Bool) && !isnan(lower) && isfinite(upper) && upper > lower || error("interval_upper requires a finite upper endpoint greater than its lower endpoint")
    return upper
end

# The dense linear-algebra builtins. A table the program builds entry by
# entry is a vector of rows, and an input or a library result a Matrix;
# each helper reads either as a dense matrix and returns the library's
# result, reading only the lower triangle of a self-adjoint operand.
_qvr_dense(a::AbstractMatrix) = a
_qvr_dense(a::AbstractVector{<:AbstractVector}) = permutedims(reduce(hcat, a))
_qvr_vector(v::AbstractVector) = collect(v)

qvr_transpose(a) = permutedims(_qvr_dense(a))
qvr_adjoint(a) = Matrix(adjoint(_qvr_dense(a)))
qvr_diag(v) = Matrix(Diagonal(_qvr_vector(v)))
qvr_diagonal(a) = diag(_qvr_dense(a))
qvr_trace(a) = tr(_qvr_dense(a))
qvr_outer(u, v) = _qvr_vector(u) * transpose(_qvr_vector(v))
qvr_kron(a, b) = kron(_qvr_dense(a), _qvr_dense(b))
qvr_cholesky(a) = Matrix(cholesky(Hermitian(_qvr_dense(a), :L)).L)
qvr_solve(a, b::AbstractVector{<:Number}) = _qvr_dense(a) \ _qvr_vector(b)
qvr_solve(a, b) = _qvr_dense(a) \ _qvr_dense(b)
qvr_inverse(a) = inv(_qvr_dense(a))
qvr_det(a) = det(_qvr_dense(a))
qvr_logdet_pd(a) = logdet(cholesky(Hermitian(_qvr_dense(a), :L)))
qvr_eigvalsh(a) = eigvals(Hermitian(_qvr_dense(a), :L))
qvr_svdvals(a) = svdvals(_qvr_dense(a))
qvr_lstsq(a, b::AbstractVector{<:Number}, rtol) = pinv(_qvr_dense(a); rtol=rtol) * _qvr_vector(b)
qvr_lstsq(a, b, rtol) = pinv(_qvr_dense(a); rtol=rtol) * _qvr_dense(b)
qvr_matrix_rank(a, rtol) = rank(_qvr_dense(a); rtol=rtol)
qvr_expm(a) = exp(_qvr_dense(a))
qvr_logm_spd(a) = Matrix(log(Hermitian(_qvr_dense(a), :L)))
qvr_sqrtm_spd(a) = Matrix(sqrt(Hermitian(_qvr_dense(a), :L)))
qvr_powm_spd(a, p) = Matrix(Hermitian(_qvr_dense(a), :L)^p)

# A triangular operand as the triangle the builtin reads: the lower or
# upper triangle, with ones on the diagonal for a unit one. Booleans
# arrive as 1 or 0.
function _qvr_triangle(a, lower, unit)
    m = _qvr_dense(a)
    if lower != 0
        return unit != 0 ? UnitLowerTriangular(m) : LowerTriangular(m)
    end
    return unit != 0 ? UnitUpperTriangular(m) : UpperTriangular(m)
end
_qvr_rhs(b::AbstractVector{<:Number}) = _qvr_vector(b)
_qvr_rhs(b) = _qvr_dense(b)
qvr_triangular_solve(a, b, lower, unit) = _qvr_triangle(a, lower, unit) \ _qvr_rhs(b)
qvr_cholesky_solve(factor, b, lower) =
    Cholesky(Matrix(_qvr_triangle(factor, lower, 0)), lower != 0 ? :L : :U, 0) \ _qvr_rhs(b)
qvr_matrix_power(a, n) = _qvr_dense(a)^n

# The QR factors as the runtime's Householder factorization gives them:
# "reduced" keeps min(m, n) columns of q and rows of r, "complete" all m.
function qvr_qr_q(a, mode)
    m = _qvr_dense(a)
    q = qr(m).Q
    return mode == "complete" ? q * Matrix(I, size(m, 1), size(m, 1)) : Matrix(q)
end
function qvr_qr_r(a, mode)
    m = _qvr_dense(a)
    r = qr(m).R
    mode == "complete" || return r
    return vcat(r, zeros(eltype(r), size(m, 1) - size(r, 1), size(m, 2)))
end
qvr_svd_u(a, full) = svd(_qvr_dense(a); full=full != 0).U
qvr_svd_s(a, full) = svd(_qvr_dense(a); full=full != 0).S
qvr_svd_v(a, full) = Matrix(svd(_qvr_dense(a); full=full != 0).V)
qvr_slogdet_sign(a) = logabsdet(_qvr_dense(a))[2]
qvr_slogdet_logabs(a) = logabsdet(_qvr_dense(a))[1]
qvr_eigh_values(a) = eigen(Hermitian(_qvr_dense(a), :L)).values
qvr_eigh_vectors(a) = eigen(Hermitian(_qvr_dense(a), :L)).vectors
qvr_pinv(a, rtol, hermitian) =
    pinv(hermitian != 0 ? Matrix(Hermitian(_qvr_dense(a), :L)) : _qvr_dense(a); rtol=rtol)
qvr_vector_norm(v, p) = norm(_qvr_vector(v), p)

# A matrix norm by the name of its order: the Frobenius and nuclear norms,
# the largest and smallest column sum of magnitudes (1, -1), singular
# value (2, -2), and row sum of magnitudes (inf, -inf).
function qvr_matrix_norm(a, ord)
    m = _qvr_dense(a)
    ord == "fro" && return norm(m)
    ord == "nuc" && return sum(svdvals(m))
    ord == "1" && return opnorm(m, 1)
    ord == "-1" && return minimum(sum(abs.(m); dims=1))
    ord == "2" && return opnorm(m, 2)
    ord == "-2" && return minimum(svdvals(m))
    ord == "inf" && return opnorm(m, Inf)
    ord == "-inf" && return minimum(sum(abs.(m); dims=2))
    error("matrix_norm has no order $ord")
end

# The condition number: the ratio of extreme singular values for the
# orders 2 and -2, and otherwise the norm of the matrix times the norm of
# its inverse.
function qvr_cond(a, ord)
    m = _qvr_dense(a)
    ord == "2" && return cond(m, 2)
    ord == "-2" && return 1 / cond(m, 2)
    return qvr_matrix_norm(m, ord) * qvr_matrix_norm(inv(m), ord)
end
