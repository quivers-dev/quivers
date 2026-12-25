"""A sharing constraint may equate an alphabet.

A functor parameter or a computation's module parameter refines its
signature with with family NAME = PATH and now also with
with alphabet NAME = PATH, which requires the argument's alphabet to be
the given one. v0.97.0 did not parse with alphabet, so no released file
writes it; the word alphabet was already a keyword where a signature
declares an alphabet, and a family constraint, several constraints, and an
alphabet declared beside a family constraint keep their meaning, as the
probes show.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="alphabet_sharing",
    probes=(
        IdentityProbe(
            name="family-sharing-unchanged",
            source=b"""signature Kernel
    family Score : Type
    define base() : Score !{}

signature Task
    family Score : Type
    define keep(s : Score) : Score !{}

module Run(K : Kernel, T : Task with family Score = K.Score)
    export define kept() : K.Score !{} =
        let s <- K.base()
        T.keep(s)

module Half : Kernel
    export family Score : Type = Real
    export define base() : Score !{} =
        return 0.5

module Same : Task
    export family Score : Type = Real
    export define keep(s : Score) : Score !{} =
        return s

module Kept = Run(Half, Same)
""",
        ),
        IdentityProbe(
            name="two-family-constraints",
            source=b"""signature Kernel
    family A : Type
    family B : Type
    define pair() : A * B !{}

signature Task
    family A : Type
    family B : Type
    define swap(p : A * B) : B * A !{}

module Run(K : Kernel, T : Task with family A = K.A with family B = K.B)
    export define swapped() : K.B * K.A !{} =
        let p <- K.pair()
        T.swap(p)

module Pairs : Kernel
    export family A : Type = Real
    export family B : Type = Int
    export define pair() : A * B !{} =
        return (0.5, 1)

module Swap : Task
    export family A : Type = Real
    export family B : Type = Int
    export define swap(p : A * B) : B * A !{} =
        return (p[1], p[0])

module Swapped = Run(Pairs, Swap)
""",
        ),
        IdentityProbe(
            name="computation-module-parameter-family",
            source=b"""signature Carrier
    family T : Type
    define unit() : T !{}

module Reals : Carrier
    export family T : Type = Real
    export define unit() : T !{} =
        return 1.0

define unit_of(module M : Carrier with family T = Real) : Real !{} =
    M.unit()

define one() : Real !{} =
    unit_of(Reals)
""",
        ),
        IdentityProbe(
            name="alphabet-identifier-elsewhere",
            source=b"""signature Kernel
    alphabet Input
    family Score : Type
    define base() : Score !{}

signature Task
    alphabet Input
    family Score : Type
    define keep(s : Score) : Score !{}

module Run(K : Kernel, T : Task with family Score = K.Score)
    export define kept() : K.Score !{} =
        let s <- K.base()
        T.keep(s)

module Half : Kernel
    export object Input : {a, b}
    export family Score : Type = Real
    export define base() : Score !{} =
        return 0.5

module Same : Task
    export object Input : {c}
    export family Score : Type = Real
    export define keep(s : Score) : Score !{} =
        return s

module Kept = Run(Half, Same)
""",
        ),
    ),
)
