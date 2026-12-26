"""A field of a declared family has a type a deduction generates.

``family F`` may give a constructor a field of type ``D.Item``, or of
another family ``D`` generates. v0.97.0 read the fields before the
deductions and refused the type, so no released file holds such a field, and
one written now has the tree v0.97.0 gave it.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="generated_field_types",
    probes=(
        IdentityProbe(
            name="field-of-a-deduction-s-items",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms a, b
    rule start : |- a

family Box : Type deriving (Eq)
    constructor Only : D.Item -> Box

test "boxes" =
    expect Box.eq(Only(D.a), Only(D.a))
    expect not Box.eq(Only(D.a), Only(D.b))
""",
        ),
    ),
)
