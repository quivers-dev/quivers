"""Enriched category structures: ends, coends, Kan extensions, and optics.

This subpackage contains canonical implementations of advanced enriched
category structures, organized thematically:

- `ends_coends`: ends and coends (generalized joins and meets);
- `kan_extensions`: Kan extensions (indexed re-mapping);
- `weighted_limits`: weighted limits and colimits;
- `profunctors`: profunctors (V-valued bimodules);
- `yoneda`: the Yoneda embedding and representable profunctors;
- `day_convolution`: Day convolution on presheaves;
- `optics`: optics (composable bidirectional transformations).
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.enriched.ends_coends import coend, end
    from quivers.enriched.kan_extensions import (
        ObjectMap,
        Projection,
        Inclusion,
        left_kan,
        right_kan,
    )
    from quivers.enriched.weighted_limits import (
        Weight,
        weighted_limit_morphisms,
        weighted_colimit_morphisms,
        representable_weight,
        terminal_weight,
    )
    from quivers.enriched.profunctors import Profunctor
    from quivers.enriched.yoneda import (
        Presheaf,
        representable_profunctor,
        corepresentable_profunctor,
        yoneda_embedding,
        yoneda_lemma,
        yoneda_density,
        verify_yoneda_preserves_composition,
    )
    from quivers.enriched.day_convolution import (
        day_convolution,
        day_unit,
        day_convolution_profunctors,
    )
    from quivers.enriched.optics import (
        Optic,
        Lens,
        Prism,
        Adapter,
        Grate,
        ComposedOptic,
        compose_optics,
    )

__all__ = [
    # ends_coends
    "coend",
    "end",
    # kan_extensions
    "ObjectMap",
    "Projection",
    "Inclusion",
    "left_kan",
    "right_kan",
    # weighted_limits
    "Weight",
    "weighted_limit_morphisms",
    "weighted_colimit_morphisms",
    "representable_weight",
    "terminal_weight",
    # profunctors
    "Profunctor",
    # yoneda
    "Presheaf",
    "representable_profunctor",
    "corepresentable_profunctor",
    "yoneda_embedding",
    "yoneda_lemma",
    "yoneda_density",
    "verify_yoneda_preserves_composition",
    # day_convolution
    "day_convolution",
    "day_unit",
    "day_convolution_profunctors",
    # optics
    "Optic",
    "Lens",
    "Prism",
    "Adapter",
    "Grate",
    "ComposedOptic",
    "compose_optics",
]

__getattr__, __dir__ = lazy_package(__name__)
