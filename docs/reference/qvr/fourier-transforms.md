# Fourier transforms

QVR's spectral builtins compute the [discrete Fourier transform](https://en.wikipedia.org/wiki/Discrete_Fourier_transform) (DFT) along one axis of a tensor, its inverse, the half-spectrum transforms of real samples, the frequency grids of all four, and the analytic signal. Each is a tensor kernel ([`TensorKernelSpec`][quivers.qiec.tensor_kernels.TensorKernelSpec]) with one batched implementation in [`quivers.core.signal`][quivers.core.signal], which the reference machine and the compiled runtime both run, so a program's spectra agree between the two to rounding and the compiled runtime differentiates through them.

<!-- compile: qiec -->
```qvr
define power(x : Real[Fin 64]) : Real[Fin 33] !{} =
    let w = taper(kind="hann", length=64, symmetric=false)
    let spectrum = rdft(x * w)
    return re(spectrum * conj(spectrum)) / sum(w * w)
```

## The transforms

For $n$ samples $x_0, \ldots, x_{n-1}$ along the transformed axis,

$$
X_k = \sum_{t=0}^{n-1} x_t \, e^{-2 \pi i k t / n},
\qquad
x_t = \frac{1}{n} \sum_{k=0}^{n-1} X_k \, e^{2 \pi i k t / n}.
$$

| Builtin | Type | Value |
| --- | --- | --- |
| `dft(x)` | `F[..., N] -> Complex[..., N]` | $X_k$ for $k = 0, \ldots, N - 1$ |
| `idft(x)` | `F[..., N] -> Complex[..., N]` | the inverse, $x_t$ from $X_k$ |
| `rdft(x)` | `Real[..., N] -> Complex[..., N / 2 + 1]` | $X_k$ for $k = 0, \ldots, \lfloor N / 2 \rfloor$, the rest following from $X_{n-k} = \bar X_k$ |
| `irdft(x, n=M)` | `Complex[..., M / 2 + 1] -> Real[..., M]` | the real samples whose `rdft` is `x` |
| `dft_frequencies(n=N, spacing=d)` | `-> Real[N]` | the frequency of each `dft` coefficient, $k / (N d)$ for $k < N / 2$ and $(k - N) / (N d)$ after |
| `rdft_frequencies(n=N, spacing=d)` | `-> Real[N / 2 + 1]` | $k / (N d)$ for each `rdft` coefficient |
| `analytic(x)` | `Real[..., N] -> Complex[..., N]` | the [analytic signal](https://en.wikipedia.org/wiki/Analytic_signal) $x + i \mathcal{H}x$ |

`F` is `Real` or `Complex`, and $N / 2$ is integer division. The frequencies are in cycles per unit of `spacing` (`spacing=0.001` for samples a millisecond apart gives hertz).

`irdft` needs its output length `n`: $M$ and $M + 1$ samples have half spectra of one length when $M$ is even. It reads only the real parts of the zero-frequency coefficient and, for even $M$, the Nyquist coefficient, as Hermitian symmetry requires, so the gradient with respect to their imaginary parts is zero.

`analytic` removes the negative frequencies of the DFT and doubles the positive ones, as SciPy's `hilbert` does. Its real part is the signal, its imaginary part the [Hilbert transform](https://en.wikipedia.org/wiki/Hilbert_transform), `abs` of it the amplitude envelope and `arg` the instantaneous phase.

## Options

| Option | Builtins | Default | Meaning |
| --- | --- | --- | --- |
| `axis` | all but the frequency grids | `-1` | the axis transformed, counted from the outermost (`0`) or, when negative, from the innermost |
| `n` | `dft`, `idft`, `rdft`, `analytic` | `0` | the transform length: `0` keeps the axis's length; a longer one pads with zeros, a shorter one truncates |
| `norm` | the four transforms | `"backward"` | `"backward"` scales the inverse by $1 / n$, `"ortho"` both directions by $1 / \sqrt n$, `"forward"` the forward by $1 / n$ |
| `spacing` | the frequency grids | `1.0` | the sample spacing $d$ |

The checked term stores `axis` counted from the innermost axis, so the leading axes a runtime adds for a batch never shift it.

A result axis whose length a transform changes is stated from the literal extent of the operand's axis: `rdft` of `Real[Fin 64]` is `Complex[Fin 33]`. A call whose result length depends on an abstract extent is refused when the module is checked. The other refusals of the spectral builtins are:

| Code | Meaning |
| --- | --- |
| `kernel:<name>:element` | entries outside `Real` and `Complex`, or a `Complex` signal for `rdft` or `analytic`, which take real samples |
| `kernel:<name>:rank` | the signal has no axis to transform |
| `kernel:<name>:axis` | `axis` names no axis of the signal |
| `kernel:<name>:n` | a transform length below its least value (`irdft` needs at least one sample), or a frequency grid's length that is not an index |
| `kernel:<name>:extent` | a result length that depends on an abstract extent, or an `irdft` whose coefficient axis does not hold `n / 2 + 1` entries |
| `kernel:<name>:spacing` | a frequency grid's spacing that is not positive |

with the arity and option codes of the [linear-algebra builtins](linear-algebra.md#types-and-batching).

## Worked example: a periodogram

The periodogram of a [Hann-tapered](https://en.wikipedia.org/wiki/Hann_function) segment estimates the [power spectral density](https://en.wikipedia.org/wiki/Spectral_density) at the `rdft` frequencies; `power` above returns it, normalized by the taper's energy so that a white-noise input of unit variance has expected power one at every interior frequency. Doubling the interior bins gives the one-sided density SciPy's `periodogram` reports.

## Worked example: multitaper cross-spectral density

Thomson's [multitaper method](https://en.wikipedia.org/wiki/Multitaper) averages the spectra of the signal under $K$ orthogonal [Slepian tapers](https://en.wikipedia.org/wiki/Discrete_prolate_spheroidal_sequence), which `dpss` computes. For channels $x$ (rows) and tapers $w_k$, the cross-spectral density at frequency $f$ is

$$
S_{cd}(f) = \frac{1}{K} \sum_{k=1}^{K} Y_{k c}(f) \, \overline{Y_{k d}(f)},
\qquad
Y_{k c} = \mathrm{DFT}(w_k \odot x_c),
$$

and its sum over a band is a Hermitian matrix: one `rdft` per taper, `slice` for the band, and the complex product of each band with its `adjoint`.

<!-- compile: qiec -->
```qvr
define band_csd(x : Real[Fin 4, Fin 256], ones : Real[Fin 4]) : Complex[Fin 4, Fin 4] !{} =
    let tapers = dpss(length=256, half_bandwidth=2.0, count=3)
    let y0 = slice(rdft(x * outer(ones, tapers[0])), 8, 16)
    let y1 = slice(rdft(x * outer(ones, tapers[1])), 8, 16)
    let y2 = slice(rdft(x * outer(ones, tapers[2])), 8, 16)
    return (matmul(y0, adjoint(y0)) + matmul(y1, adjoint(y1)) + matmul(y2, adjoint(y2))) / 3
```

`outer(ones, tapers[k])` repeats taper $k$ across the channels, since elementwise operators take operands of one shape. The diagonal of the result is real and nonnegative, and `eigvalsh` of it gives the band's spectral principal components.

## Failures at run time

A transform's arguments are fixed by its type, so it has no run-time failure of its own.
