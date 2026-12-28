"""A declaration may not take a name the meta library newly declares.

The meta library describes the folds of a recursive group with the family
``FoldCases`` and helpers such as ``varying_group``. A module with a meta phase
has the library in scope, so a meta declaration, family or index sort of such
a module that has one of these names is refused with ``qiec-meta-name``. At
v0.98.0 the names were free. As for the names v0.98.0 added
(`quivers.cli.migrations.v0_97_0_to_v0_98_0.meta_library_names`), no rename
can be chosen for the author, so the hop refuses the file at the declaration.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Cut, Feature, IdentityProbe
from quivers.cli.migrations.v0_97_0_to_v0_98_0.meta_library_names import (
    reused_names,
    site_bound,
)

__all__: list[str] = []

GAINED_FAMILIES: tuple[str, ...] = ("FoldCases",)
"""The families, each with a constructor of its name, the library adds."""

GAINED_COMPUTATIONS: tuple[str, ...] = (
    "algebra_argument",
    "applied_fold_statics",
    "hidden_names",
    "variable_arguments",
    "varying_constructors",
    "varying_fields",
    "varying_group",
)
"""The computations the library adds."""

_DERIVING = b"\nfamily Color : Type deriving (Fold)\n    constructor Red : Color\n"


def _family(name: str) -> bytes:
    """A released file whose family takes a name of the library."""
    return f"family {name} : Type\n    constructor Cases : Int -> {name}\n".encode()


def _meta_computation(name: str) -> bytes:
    """A released file whose meta computation takes a name of the library."""
    return f"meta define {name}(n : Int) : Int !{{}} =\n    return n\n".encode()


FEATURE = Feature(
    name="meta_library_names",
    unit_collectors=(reused_names,),
    site_bound=site_bound,
    probes=(
        IdentityProbe(name="no-meta-phase", source=_family("FoldCases")),
        IdentityProbe(
            name="run-time-computation",
            source=b"define varying_group(x : Int) : Int !{} =\n    return x\n"
            + _DERIVING,
        ),
    ),
    cuts=(
        *(
            Cut(
                name=name,
                source=_family(name) + _DERIVING,
                line=1,
                column=1,
                replacement=f"rename {name!r} and every use of it",
            )
            for name in GAINED_FAMILIES
        ),
        *(
            Cut(
                name=name,
                source=_meta_computation(name),
                line=1,
                column=6,
                replacement=f"rename {name!r} and every use of it",
            )
            for name in GAINED_COMPUTATIONS
        ),
    ),
)
