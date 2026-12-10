"""Categorical structures: functors, natural transformations, adjunctions, monoidal, and traced categories."""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.categorical.functors import (
        Functor,
        IdentityFunctor,
        ComposedFunctor,
        FreeMonoidFunctor,
        IDENTITY,
    )
    from quivers.categorical.natural_transformations import (
        NaturalTransformation,
        ComponentwiseNT,
    )
    from quivers.categorical.adjunctions import Adjunction
    from quivers.categorical.monoidal import (
        MonoidalStructure,
        CartesianProductMonoidal,
        CoproductMonoidal,
        EmptySet,
        EMPTY,
    )
    from quivers.categorical.base_change import BaseChange, BoolToFuzzy
    from quivers.categorical.traced import (
        KleeneStarTrace,
        DivergentClosureError,
        TracedMonoidal,
        CompactClosedTrace,
        trace,
        partial_trace,
    )

__all__ = [
    # functors
    "Functor",
    "IdentityFunctor",
    "ComposedFunctor",
    "FreeMonoidFunctor",
    "IDENTITY",
    # natural_transformations
    "NaturalTransformation",
    "ComponentwiseNT",
    # adjunctions
    "Adjunction",
    # monoidal
    "MonoidalStructure",
    "CartesianProductMonoidal",
    "CoproductMonoidal",
    "EmptySet",
    "EMPTY",
    # base_change
    "BaseChange",
    "BoolToFuzzy",
    # traced
    "KleeneStarTrace",
    "DivergentClosureError",
    "TracedMonoidal",
    "CompactClosedTrace",
    "trace",
    "partial_trace",
]

__getattr__, __dir__ = lazy_package(__name__)
