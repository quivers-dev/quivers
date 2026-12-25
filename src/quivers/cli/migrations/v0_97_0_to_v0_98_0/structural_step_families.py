"""Every deduction with finite witnesses has the families of a structural step.

A step of a structural law has a position and a substitution, whose types
are ``D.StructuralPosition`` and ``D.StructuralSubstitution``. v0.97.0
declared them for a deduction with laws alone, and refused their names below
any other deduction and below a deduction bound. They are now members of
every deduction with finite witnesses and of a bound whose semiring is the
Booleans. The names are paths below the deduction's name, which no
declaration of a file may take, and an item constructor of either name keeps
its reading as a value, so every released file migrates unchanged.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="structural_step_families",
    probes=(
        IdentityProbe(
            name="atoms-named-as-the-families",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms StructuralPosition, StructuralSubstitution
    rule start : |- StructuralPosition
    rule next : StructuralPosition |- StructuralSubstitution

define found() : Bool !{} =
    let result <- D.Certificate.search(D.weighted_nil, D.StructuralSubstitution, 10, 100)
    case result
        D.WitnessResult.Proved(proof) =>
            return true
        _ =>
            return false

test "found" =
    expect found()
""",
        ),
        IdentityProbe(
            name="step-families-of-a-deduction-without-laws",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms a
    rule start : |- a

define depth(position : D.StructuralPosition) : Int !{} =
    case position
        D.StructuralPosition.end =>
            return 0
        D.StructuralPosition.next(index, rest) =>
            let below <- depth(rest)
            return below + 1
""",
        ),
    ),
)
