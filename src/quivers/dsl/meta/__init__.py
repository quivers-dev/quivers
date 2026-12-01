"""The meta phase of QVR: check-time evaluation, generated declarations, deriving.

A module's meta phase holds its ``meta`` declarations, ``static assert``
statements, splices (``$gen(args)``), and deriving requests. It is checked
and evaluated by the reference machine while the module is checked; the
declarations it generates are spliced into the run-time module and checked
like hand-written ones.

* `expand_meta` runs the meta phase of a parsed module.
* `quivers.dsl.meta.reflect` relates checked families, quoted syntax, and
  source syntax.
* `quivers.dsl.meta.universe` builds and reads meta-phase values.
* `quivers.dsl.meta.library` loads the meta-phase prelude and the built-in
  deriving handlers, both written in QVR.
"""

from quivers.dsl.meta.library import MetaLibrary, meta_library
from quivers.dsl.meta.phase import (
    META_FUEL,
    GeneratedDeclaration,
    MetaExpansion,
    StaticAssertion,
    expand_meta,
    has_meta_surface,
)
from quivers.dsl.meta.provenance import MetaProvenance, provenance_digest

__all__ = [
    "META_FUEL",
    "GeneratedDeclaration",
    "MetaExpansion",
    "MetaLibrary",
    "MetaProvenance",
    "StaticAssertion",
    "expand_meta",
    "has_meta_surface",
    "meta_library",
    "provenance_digest",
]
