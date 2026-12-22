"""A number variable plus a numeral as an argument of a deduction pattern.

The grammar gains one alternative and drops nothing. An argument of an
applied pattern may be ``N + k``, a variable plus a numeral, which fills a
slot that holds an ``Int``: a premise matches a number of at least ``k``
and binds ``N`` to the number less ``k``, and a conclusion builds ``N``'s
number plus ``k``. At v0.96.0 a numeral after ``+`` was a syntax error,
since the right side of a coproduct is a type, so no released file writes
the form.

A coproduct ``A + B`` keeps its parse wherever it was written, a pattern
argument included: the new alternative applies only when ``+`` is followed
by a numeral, which no type is. The probe pins a coproduct written as an
argument of a pattern, the released form the new one shares a spelling
with.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe

FEATURE = Feature(
    name="numeral_offsets",
    probes=(
        IdentityProbe(
            name="coproduct-argument",
            source=b"""object Word : FinSet 4

deduction G : Word -> Word [start=S]
    atoms S, A, B
    rule r : span(I, K, A + B) |- span(I, K, S)
""",
        ),
    ),
)

__all__: list[str] = []
