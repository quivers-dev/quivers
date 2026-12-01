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
* `quivers.dsl.meta.provenance` digests a generated declaration together
  with its meta inputs.
"""

from quivers.dsl.meta.library import (
    LIBRARY_DIRECTORY,
    LIBRARY_FILES,
    MetaLibrary,
    declared_names,
    meta_library,
)
from quivers.dsl.meta.phase import (
    META_FUEL,
    GeneratedDeclaration,
    MetaExpansion,
    StaticAssertion,
    expand_meta,
    has_meta_surface,
)
from quivers.dsl.meta.provenance import (
    MetaProvenance,
    SyntaxValue,
    canonical_syntax,
    provenance_digest,
)
from quivers.dsl.meta.reflect import (
    ReflectionError,
    describe_family,
    read_declarations,
    syn_static,
    syn_type,
    syn_type_of_kernel,
)
from quivers.dsl.meta.universe import (
    SCALAR_TYPES,
    MetaField,
    MetaUniverse,
    MetaValueError,
    read_bool,
    read_int,
    read_real,
    read_string,
)

__all__ = [
    "LIBRARY_DIRECTORY",
    "LIBRARY_FILES",
    "META_FUEL",
    "SCALAR_TYPES",
    "GeneratedDeclaration",
    "MetaExpansion",
    "MetaField",
    "MetaLibrary",
    "MetaProvenance",
    "MetaUniverse",
    "MetaValueError",
    "ReflectionError",
    "StaticAssertion",
    "SyntaxValue",
    "canonical_syntax",
    "declared_names",
    "describe_family",
    "expand_meta",
    "has_meta_surface",
    "meta_library",
    "provenance_digest",
    "read_bool",
    "read_declarations",
    "read_int",
    "read_real",
    "read_string",
    "syn_static",
    "syn_type",
    "syn_type_of_kernel",
]
