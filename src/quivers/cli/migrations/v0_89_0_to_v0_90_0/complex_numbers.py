"""Imaginary literals and value calls in draw arguments.

The release adds one grammar rule. ``let_imaginary`` is a number followed
directly by ``i``, as in ``2.5i``, ``1i`` or ``.5e-3i``, the imaginary
number of that magnitude, read wherever a numeric literal is an
expression. At v0.89.0 a number followed directly by ``i`` did not parse
in an expression: the lexer read the number and then the identifier ``i``,
and no expression rule juxtaposes two atoms, so no released source changes
shape. The collision probe over the corpus and the fenced documentation
blocks finds no number written directly before ``i`` or before a word
that starts with ``i``; a number and the name ``i`` with a space between
them keep their released reading, as the probes below show.

The release adds the builtin type ``Complex`` and the builtins ``complex``,
``polar``, ``cis``, ``re``, ``im``, ``conj`` and ``arg``, the Fourier
transforms ``dft``, ``idft``, ``rdft``, ``irdft``, ``dft_frequencies``,
``rdft_frequencies`` and ``analytic``, and the filtering builtins
``convolve``, ``correlate``, ``segmented_fir``, ``lfilter``, ``lfilter_zi``,
``filtfilt``,
``sosfilt``, ``sosfiltfilt``, ``resample_poly``, ``taper``,
``kaiser_taper`` and ``dpss``. Builtin names resolve after every name the
source binds, so a computation, parameter or local with one of these names
keeps its meaning, and each word stays an identifier everywhere: each is a
contextual keyword.

The release also reads the call of a pure builtin in a draw's argument
list, such as ``loc=[complex(0.0, 1.0)]``, as the value it computes. The
draw grammar parsed such a call as a nested distribution at v0.89.0 as it
does now, and the lowering refused it as a value, so no source that checked
changes meaning.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

BUILTIN_NAMES: tuple[str, ...] = (
    "complex",
    "polar",
    "cis",
    "re",
    "im",
    "conj",
    "arg",
    "dft",
    "idft",
    "rdft",
    "irdft",
    "dft_frequencies",
    "rdft_frequencies",
    "analytic",
    "convolve",
    "correlate",
    "segmented_fir",
    "lfilter",
    "lfilter_zi",
    "filtfilt",
    "sosfilt",
    "sosfiltfilt",
    "resample_poly",
    "taper",
    "kaiser_taper",
    "dpss",
)

FEATURE = Feature(
    name="complex_numbers",
    keywords=tuple(
        Keyword(word=word, policy="contextual") for word in ("Complex", *BUILTIN_NAMES)
    ),
    probes=(
        IdentityProbe(
            name="number-and-name-i",
            source=b"""define scaled(i : Real) : Real !{} =
    let doubled = 2 * i
    return doubled + 0.5 * i
""",
        ),
        IdentityProbe(
            name="index-named-i",
            source=b"""define total(xs : Real[Fin 3]) : Real !{} =
    return sum over i : Fin 3. xs[i] * 2.0
""",
        ),
        IdentityProbe(
            name="locals-named-like-builtins",
            source=b"""define use(x : Real) : Real !{} =
    let re = x * 2.0
    let taper = re + 1.0
    let arg = taper - x
    return arg
""",
        ),
        IdentityProbe(
            name="computation-named-convolve",
            source=b"""define convolve(x : Real, y : Real) : Real !{} =
    return x * y

define use(x : Real) : Real !{} =
    let c <- convolve(x, 2.0)
    return c
""",
        ),
        IdentityProbe(
            name="computation-named-segmented-fir",
            source=b"""define segmented_fir(value : Real) : Real !{} =
    return value + 1.0

define use(value : Real) : Real !{} =
    let result <- segmented_fir(value)
    return result
""",
        ),
        IdentityProbe(
            name="complex-constructor",
            source=b"""define rotate(z : Complex) : Complex !{} =
    return z * complex(0.0, 1.0)
""",
        ),
    ),
)

__all__: list[str] = []
