"""A functor's ascription is matched where the functor is declared.

``module F(A : S) : R`` ascribes its body the signature ``R``. The body is
now matched against ``R`` once, at the parameters' signatures, whether or
not the functor is applied, and a body that does not match is refused at
the ascription. v0.97.0 matched it only at each application, so it
accepted a functor that no file applied and whose body does not match;
that file is refused at the functor, with the compiler's finding, since no
rewrite gives the body the signature it claims. An applied functor whose
body does not match was refused at v0.97.0 too, and is refused here at
the functor. So is an ascription that names no signature, which v0.97.0
read only at an application. A functor whose body matches migrates
unchanged.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Cut, Feature, IdentityProbe
from quivers.cli.migrations.v0_97_0_to_v0_98_0._refusals import (
    NewRefusal,
    no_sites,
    refused_at,
)

__all__: list[str] = []

_REFUSAL = NewRefusal(
    kinds=("module_decl",),
    requires=("parameters",),
    at=("signature", "sealed"),
    codes=("signature-mismatch", "signature-item"),
    change=(
        "a functor's body is now matched against its ascription where the "
        "functor is declared, at its parameters' signatures, whether or not it "
        "is applied, and the compiler refuses this one"
    ),
    remedy=(
        "correct the body or the ascription so that they match at the "
        "parameters' signatures, or remove the ascription"
    ),
)

_UNMATCHED = b"""signature Axis
    alphabet Component

signature Indexed
    alphabet Component
    define zero() : Real[Component] !{}

module Joined(A : Axis, B : Axis) : Indexed
    export family Component : Type = <left : A.Component, right : B.Component>
    export define zero() : Real[Component] !{} =
        return for k : Component. 0.0
"""

FEATURE = Feature(
    name="functor_ascriptions",
    handles=(
        "signature-mismatch",
        "signature-item",
    ),
    unit_collectors=(refused_at(_REFUSAL),),
    site_bound=no_sites,
    probes=(
        IdentityProbe(
            name="matching-functor",
            source=_UNMATCHED.replace(
                b"signature Indexed\n    alphabet Component",
                b"signature Indexed\n    family Component : Type",
            ),
        ),
    ),
    cuts=(
        Cut(
            name="unapplied-unmatched-functor",
            source=_UNMATCHED,
            line=8,
            column=1,
            replacement="remove the ascription",
        ),
    ),
)
