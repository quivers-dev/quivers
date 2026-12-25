"""New library names leave a released declaration of the same name in force.

This release adds the conversions ``inj[k](x)`` into a sum, ``from_int[T](k)``
from a position, ``ordinal(x)`` of a value of a finite type, and the axis
isomorphism ``reindex_axis[U](x)``. None is a keyword: each is a library
computation, and a module's own declaration shadows a library name, so a
released file that declares a computation under one of these names, and
calls it in a ``let ... <-`` binding as every computation is called, keeps
calling its own. The hop rewrites nothing for them; the
probes pin that such a file migrates unchanged. Where the hop itself writes
a library name, the framework checks that the name reaches the library
(`quivers.cli.migrations._features.Feature.emits`).
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []


def _declares(name: str) -> bytes:
    """A released file that declares and calls a computation named ``name``."""
    return (
        f"define {name}(x : Real) : Real !{{}} =\n"
        "    return x + 1.0\n\n"
        "define twice(x : Real) : Real !{} =\n"
        f"    let y <- {name}(x)\n"
        f"    let z <- {name}(y)\n"
        "    return z\n"
    ).encode()


FEATURE = Feature(
    name="library_names",
    probes=tuple(
        IdentityProbe(name=f"declared-{name.replace('_', '-')}", source=_declares(name))
        for name in ("inj", "from_int", "ordinal", "reindex_axis")
    ),
)
