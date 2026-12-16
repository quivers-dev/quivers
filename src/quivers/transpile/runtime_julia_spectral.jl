using FFTW

# The discrete Fourier transforms of one vector as the runtime's spectral
# kernels compute them. The signal is cut or zero-padded to `n` points,
# and `norm` scales the forward transform by 1 ("backward"), 1/sqrt(n)
# ("ortho") or 1/n ("forward"), the inverse by the reciprocal factor.

function _qvr_fit_length(x::AbstractVector, n::Integer)
    y = complex.(float.(x))
    length(y) >= n && return y[1:n]
    return vcat(y, zeros(eltype(y), n - length(y)))
end

function _qvr_dft_scale(n::Integer, norm::AbstractString, inverse::Bool)
    norm == "ortho" && return 1 / sqrt(n)
    norm in ("backward", "forward") || error("a Fourier transform has no normalization $norm")
    return (norm == "backward") == inverse ? 1 / n : 1.0
end

# The unnormalized transform. FFTW plans transforms of machine floats; an
# automatic-differentiation number takes the same linear map as a product
# with the transform's matrix, whose derivative is the map itself. The
# exponent is reduced modulo `n` so each entry is a root of unity to the
# precision of one rounding.
const _QvrFFTWNumber = Union{ComplexF32,ComplexF64}
_qvr_unscaled_dft(y::AbstractVector{<:_QvrFFTWNumber}, inverse::Bool) =
    inverse ? bfft(y) : fft(y)
function _qvr_unscaled_dft(y::AbstractVector, inverse::Bool)
    n = length(y)
    sign = inverse ? 2 : -2
    w = [cispi(sign * mod((j - 1) * (k - 1), n) / n) for k in 1:n, j in 1:n]
    return w * y
end

qvr_dft(x, n, norm) = _qvr_unscaled_dft(_qvr_fit_length(x, n), false) .* _qvr_dft_scale(n, norm, false)
qvr_idft(x, n, norm) = _qvr_unscaled_dft(_qvr_fit_length(x, n), true) .* _qvr_dft_scale(n, norm, true)
qvr_rdft(x, n, norm) = qvr_dft(x, n, norm)[1:(div(n, 2) + 1)]

# The real signal whose half spectrum is `x`: the Hermitian extension of
# the half spectrum, cut or zero-padded to n/2 + 1 bins, transformed back,
# its real part kept, which reads only the real parts of the zero and
# Nyquist bins.
function qvr_irdft(x, n, norm)
    h = _qvr_fit_length(x, div(n, 2) + 1)
    full = [k <= div(n, 2) + 1 ? h[k] : conj(h[n - k + 2]) for k in 1:n]
    return real.(_qvr_unscaled_dft(full, true) .* _qvr_dft_scale(n, norm, true))
end

# The sample frequencies of the bins, in cycles per unit of `spacing`.
qvr_dft_frequencies(n, spacing) =
    [(k - 1 < div(n + 1, 2) ? k - 1 : k - 1 - n) * (1 / (n * spacing)) for k in 1:n]
qvr_rdft_frequencies(n, spacing) = [(k - 1) * (1 / (n * spacing)) for k in 1:(div(n, 2) + 1)]
