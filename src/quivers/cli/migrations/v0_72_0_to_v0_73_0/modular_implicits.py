"""Module parameters of computations and implicit module instances.

The release lets a computation take modules: ``module D : S`` among its
parameters binds a module that each call passes, and ``{module D : S}``
binds one that calls leave to instance resolution. ``implicit module I :
S ...`` declares a module (or a functor) a candidate for such parameters.
Static interpretation specializes the computation at every module argument
and removes the module parameters before compilation.

Hop kind: identity. The parameter forms are new alternatives of the
parameter list that start with ``module`` or ``{``, which no v0.72.0
parameter does (a v0.72.0 parameter starts with its name), and
``implicit`` starts a new declaration, so no v0.72.0 form changes its parse
or its meaning.

Probe: ``implicit`` and ``module`` used as ordinary names (a computation
and its parameters, ``let`` binders, calls, an effect's operations and
instances, a program's parameters) parse at v0.72.0 and at HEAD to
identical trees, and the hop leaves the file unchanged.

Keywords: ``implicit``, contextual; ``keyword_collisions.py`` reports zero
corpus hits (logs/functors/keywords-implicit.txt). ``module`` is declared
by the ``module_signatures`` feature.

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_COMPUTATION = b"""define implicit(module : Int, implicit_value : Int) : Int !{} =
    let implicit_sum = module + implicit_value
    let result <- implicit(implicit_sum, module)
    return result
"""

_EFFECTS = b"""effect Implicit
    implicit : Int -> Bool

instance module : Implicit
"""

_PROGRAM = b"""object Item : FinSet 3
object Score : Real 1

program implicit(module : Real) : Item -> Score
    let draw <- sample Normal(loc=module, scale=1.0)
    return draw

export implicit
"""

FEATURE = Feature(
    name="modular_implicits",
    probes=(
        IdentityProbe(name="computation-names", source=_COMPUTATION),
        IdentityProbe(name="effect-names", source=_EFFECTS),
        IdentityProbe(name="program-names", source=_PROGRAM),
    ),
    keywords=(Keyword(word="implicit", policy="contextual"),),
)
"""The identity contribution of module parameters and implicits to the hop."""

__all__: list[str] = []
