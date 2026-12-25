"""``Seq.fold`` folds a sequence of the meta phase.

The meta library's ``Seq`` now derives its fold. At v0.97.0 no name
``Seq.fold`` resolved, so no released file reads it. A recursion over a
sequence's constructors keeps its spelling and meaning, so the hop has nothing
to rewrite.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="sequence_folds",
    probes=(
        IdentityProbe(
            name="a-case-over-a-sequence",
            source=b"""meta define second(xs : Seq[String]) : Seq[String] !{} =
    case xs
        SeqNil =>
            return SeqNil
        SeqCons(_, tail) =>
            return tail
""",
        ),
    ),
)
