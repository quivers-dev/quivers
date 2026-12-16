# Convolution and filtering

QVR's filtering builtins convolve and correlate tensors along an axis, run [linear time-invariant](https://en.wikipedia.org/wiki/Linear_time-invariant_system) filters given by a rational transfer function or by second-order sections, filter with zero phase, resample by a rational factor, and build the classical data tapers. Like the [Fourier transforms](fourier-transforms.md), each is a tensor kernel ([`TensorKernelSpec`][quivers.qiec.tensor_kernels.TensorKernelSpec]) with one batched implementation in [`quivers.core.signal`][quivers.core.signal] that the reference machine and the compiled runtime share, and the standard filters agree with the corresponding SciPy functions.

<!-- compile: qiec -->
```qvr
define band(x : Real[Fin 3, Fin 200]) : Real[Fin 3, Fin 200] !{} =
    let b = [0.067455273889, 0.0, -0.134910547778, 0.0, 0.067455273889]
    let a = [1.0, -2.67357890512, 2.992361804128, -1.674577314635, 0.412801598096]
    return filtfilt(b, a, x)
```

## Batching and fields

A builtin acts along the axis its `axis` option names (`-1`, the innermost, by default) and is applied independently along every other axis of the signal. A second operand (a convolution kernel, filter coefficients) is either a vector along the axis, shared by every channel, or a tensor of the signal's rank with its own axis at the same position and its other axes equal to the signal's, one filter per channel. Operands are `Real` or `Complex`, and a result is `Complex` when an operand is.

## Convolution and correlation

$$
(x * k)_t = \sum_j x_j \, k_{t - j},
\qquad
(x \star k)_t = \sum_j x_{j + t} \, \bar k_j.
$$

| Builtin | Type | Value |
| --- | --- | --- |
| `convolve(x, k, mode=, method=)` | `F[..., T], F[..., K] -> F[..., L]` | the [linear convolution](https://en.wikipedia.org/wiki/Convolution#Discrete_convolution) $x * k$ |
| `correlate(x, k, mode=, method=)` | as `convolve` | the [cross-correlation](https://en.wikipedia.org/wiki/Cross-correlation) $x \star k$ |

`mode` chooses the part of the full result kept, as SciPy's does: `"full"` (the default) keeps all $L = T + K - 1$ samples, `"same"` the $T$ centered on the full result, and `"valid"` the $\lvert T - K \rvert + 1$ computed without zero padding. `method` chooses the algorithm: `"direct"` sums the products by a grouped convolution, `"fft"` multiplies the transforms at a fast length at least $L$, and `"auto"` (the default) takes the direct sum when the shorter operand has at most 48 samples and the transform otherwise. The two agree to rounding, and both differentiate with respect to either operand.

## Rational filters

A filter with numerator $b$ and denominator $a$ computes

$$
a_0 y_t = \sum_{j=0}^{q} b_j x_{t-j} - \sum_{j=1}^{p} a_j y_{t-j},
$$

the [infinite impulse response](https://en.wikipedia.org/wiki/Infinite_impulse_response) filter with transfer function $H(z) = B(z) / A(z)$; `a = [1.0]` gives a finite impulse response.

| Builtin | Type | Value |
| --- | --- | --- |
| `lfilter(b, a, x)` | `F[P], F[Q], F[..., T] -> F[..., T]` | $y$, starting at rest |
| `lfilter(b, a, x, zi)` | with `zi : F[..., M]` | $y$, from the state `zi` of the transposed direct form II, $M = \max(P, Q) - 1$ |
| `lfilter_zi(b, a)` | `F[P], F[Q] -> F[M]` | the state of the steady response to a unit step, so that `lfilter(b, a, x, zi * x[0])` starts without a transient |
| `filtfilt(b, a, x, padtype=, padlen=)` | `F[P], F[Q], F[..., T] -> F[..., T]` | the [zero-phase](https://en.wikipedia.org/wiki/Zero-phase_filter) filter: forward, then backward |
| `sosfilt(sos, x)` | `F[S, 6], F[..., T] -> F[..., T]` | the cascade of [second-order sections](https://en.wikipedia.org/wiki/Digital_biquad_filter), rows `[b0, b1, b2, a0, a1, a2]` |
| `sosfiltfilt(sos, x, padtype=, padlen=)` | as `sosfilt` | the cascade forward, then backward |

`filtfilt` extends the signal at both ends by `padlen` samples (by default $3 \max(P, Q)$, as SciPy's), mirrored with a sign flip (`padtype="odd"`, the default), mirrored (`"even"`), repeated (`"constant"`) or not at all (`"none"`, with `padlen=-1` then meaning zero). It filters forward from the steady state scaled by the first sample and backward from the steady state scaled by the last forward output, then trims the extension. Its gain is $\lvert H(e^{i \omega}) \rvert^2$ and its phase zero. A high-order filter is better conditioned as second-order sections than as one polynomial pair.

The filters run SciPy's compiled recursion. Their derivatives come from the adjoint recursion, the same filter run backward in time with conjugated coefficients, and with respect to the coefficients from correlations of the input and output with that adjoint, so the compiled runtime differentiates a filter with respect to its signal, its coefficients and its initial state at the cost of two filter passes.

## Resampling

`resample_poly(x, taps, up=U, down=D)` changes the sampling rate by $U / D$ through a [polyphase filter](https://en.wikipedia.org/wiki/Polyphase_quadrature_filter): it inserts $U - 1$ zeros between samples, filters by `U * taps`, and keeps every $D$-th sample, with the factors reduced to lowest terms and the output aligned to the center of the filter as SciPy aligns it. `taps` is the anti-aliasing [FIR filter](https://en.wikipedia.org/wiki/Finite_impulse_response) designed at the upsampled rate, for instance with SciPy's `firwin`. The result has $\lceil T U / D \rceil$ samples, so `up` and `down` must be literals.

## Tapers

| Builtin | Type | Value |
| --- | --- | --- |
| `taper(kind=, length=N, symmetric=true)` | `-> Real[N]` | the `"hann"`, `"hamming"`, `"blackman"`, `"bartlett"` or `"boxcar"` [window](https://en.wikipedia.org/wiki/Window_function) |
| `kaiser_taper(length=N, beta=, symmetric=true)` | `-> Real[N]` | the [Kaiser window](https://en.wikipedia.org/wiki/Kaiser_window) of shape $\beta$ |
| `dpss(length=N, half_bandwidth=W, count=K, symmetric=true)` | `-> Real[K, N]` | the $K$ unit-energy [Slepian sequences](https://en.wikipedia.org/wiki/Discrete_prolate_spheroidal_sequence) most concentrated in $\lvert f \rvert < W / N$, most concentrated first |

A symmetric taper suits filter design and a periodic one (`symmetric=false`, SciPy's `sym=False`) spectral analysis. `half_bandwidth` is the time-half-bandwidth product $NW$, positive and below $N / 2$, and the [multitaper example](fourier-transforms.md#worked-example-multitaper-cross-spectral-density) uses three tapers at $NW = 2$.

## Failures

A call that does not fit its rule is refused when the module is checked, with the codes of the [Fourier transforms](fourier-transforms.md#options) and these:

| Code | Meaning |
| --- | --- |
| `kernel:<name>:length` | a taper length that is not an index |
| `kernel:<name>:sections` | second-order sections that are not a matrix of six columns |
| `kernel:<name>:padlen` | a padding length below `-1` |

An argument outside a builtin's domain at run time aborts with a [`KernelAbort`][quivers.qiec.tensor_kernels.KernelAbort] whose code is `signal:<name>`: a zero leading denominator coefficient $a_0$, a padding as long as the signal, a resampling factor that is not positive, or a taper's half bandwidth outside $(0, N / 2)$.

## Worked example: Savitzky-Golay smoothing

A [Savitzky-Golay filter](https://en.wikipedia.org/wiki/Savitzky%E2%80%93Golay_filter) fits a polynomial of degree $d$ to each window of $2m + 1$ samples by least squares and keeps its value at the window's center. The fit is linear in the samples, so the filter is a convolution with fixed coefficients: for $m = 2$ and $d = 2$ they are $(-3, 12, 17, 12, -3) / 35$, and `mode="same"` keeps the signal's length.

<!-- compile: qiec -->
```qvr
define smooth(x : Real[Fin 100]) : Real[Fin 100] !{} =
    let taps = [-0.0857142857142857, 0.342857142857143, 0.485714285714286, 0.342857142857143, -0.0857142857142857]
    return convolve(x, taps, mode="same")
```

The result matches SciPy's `savgol_filter(x, 5, 2, mode="constant")`, which extends with zeros as `convolve` does.

## Worked example: restarting a filter at segment boundaries

`segmented_fir(x, taps, first)` applies one real tap vector to every channel of `x`. The Boolean vector `first` marks segment starts along `axis` (the last axis by default). Each segment starts at rest, including the segment at index zero. An optional fourth argument `count` limits filtering to a prefix of the tap vector.

<!-- compile: qiec -->
```qvr
define restarted(x : Real[Fin 3], first : Bool[Fin 3]) : Real[Fin 3] !{} =
    return segmented_fir(x, [0.5, 0.5], first)
```

On $x = (2, 4, 6)$ with a segment boundary at index 2, `restarted` returns $(1, 3, 3)$. Setting `transpose=true` applies the transpose within each segment. Applying this transpose to the causal response computes the forward-then-backward FIR with both passes starting at rest.

## Worked example: rational resampling

Converting a 1 kHz recording to 600 Hz is resampling by $3 / 5$. The filter is a lowpass at the lower Nyquist frequency, designed at the upsampled rate of 3 kHz:

<!-- compile: qiec -->
```qvr
define decimate(x : Real[Fin 4, Fin 1000], taps : Real[Fin 61]) : Real[Fin 4, Fin 600] !{} =
    return resample_poly(x, taps, up=3, down=5)
```

with `taps = scipy.signal.firwin(61, 1 / 5, window=("kaiser", 5.0))`, which is SciPy's own default design for these factors at a shorter length.
