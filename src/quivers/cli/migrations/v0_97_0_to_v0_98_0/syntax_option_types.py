"""A data sort of a syntax may hold any closed type.

``[type=T]`` on a data sort takes any closed type, an applied one included
(``type=Option[Int]``), and a constructor may name a type where it names a
sort. v0.97.0 took ``Int``, ``String`` and ``Real`` alone. These keep their
spelling and meaning, so the hop has nothing to rewrite.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="syntax_option_types",
    probes=(
        IdentityProbe(
            name="the-released-sorts",
            source=b"""syntax S
    sorts
        Term : object
        Proof : object
        Index : data [type=Int]
        Weight : data [type=Real]
        Name : data [type=String, vocab=["a", "b"]]
    constructors
        Hyp : Index -> Proof
        Scaled : Weight, Proof -> Proof
        Named : Name -> Proof
        Gen : (x : Term).Proof -> Proof
""",
        ),
    ),
)
