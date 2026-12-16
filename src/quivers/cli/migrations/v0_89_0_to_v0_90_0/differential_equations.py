"""The differential-equation builtins and the ``std.ode`` and ``std.sde`` modules.

The release adds no grammar rule. A call such as
``odeint(f, x0, ts, method="rk4")`` or ``sdeint(f, g, x0, ts, z)`` parses
at both revisions as a call in value position with named options, which
at v0.89.0 named no builtin and was refused by the checked lowering: the
release gives a meaning only to source that did not check. The standard
library gains ``std.ode`` and ``std.sde``, integrators over these
builtins, which an ``import`` names and which add no syntax.

Builtin names resolve after every name the source binds, so a
computation, parameter, local binding or lambda parameter named
``odeint`` or ``sdeint`` keeps its meaning. The words stay identifiers
everywhere, so they are contextual keywords, and the probes below parse
identically at both revisions. The keyword collision probe over the
corpus and the fenced documentation blocks finds neither word outside
the integrators' own modules, tests and documentation.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

FEATURE = Feature(
    name="differential_equations",
    keywords=(
        Keyword(word="odeint", policy="contextual"),
        Keyword(word="sdeint", policy="contextual"),
    ),
    probes=(
        IdentityProbe(
            name="computation-named-like-a-builtin",
            source=b"""define odeint(x : Real) : Real !{} =
    return 2.0 * x

define use(x : Real) : Real !{} =
    let y <- odeint(x)
    return y
""",
        ),
        IdentityProbe(
            name="locals-named-like-builtins",
            source=b"""define use(odeint : Real) : Real !{} =
    let sdeint = odeint + 1.0
    return sdeint * odeint
""",
        ),
        IdentityProbe(
            name="integrator-calls",
            source=b"""define decay(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return 0.0 - x

define spread(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return 0.0 * x + 0.5

define path(x0 : Real[Fin 1], ts : Real[Fin 3]) : Real[Fin 3, Fin 1] !{} =
    return odeint(decay, x0, ts, method="rk4", adaptive=false)

define noisy(x0 : Real[Fin 1], ts : Real[Fin 3], z : Real[Fin 2, Fin 1]) : Real[Fin 3, Fin 1] !{} =
    return sdeint(decay, spread, x0, ts, z, scheme="milstein")
""",
        ),
        IdentityProbe(
            name="integrator-imports",
            source=b"""import std.ode as O
import std.sde as S

define field(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return 0.0 - x

define use(x0 : Real[Fin 1], ts : Real[Fin 3]) : Real[Fin 3, Fin 1] !{} =
    let xs <- O.rk4[1, 2](field, x0, ts)
    return xs
""",
        ),
    ),
)

__all__: list[str] = []
