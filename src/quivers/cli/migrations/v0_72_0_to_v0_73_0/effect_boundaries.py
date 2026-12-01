"""Effects as module boundaries: tunneling, evidence passing, local theories.

The release changes what effect code means in five places and adds no
syntax. (1) A request that reaches generic code only through an open row
tunnels past the handlers that code installs for the same instance; the
elaborator inserts the masks. (2) Tail-resumptive handlers are compiled by
evidence passing, which changes the compiled form and not the value or the
addresses of outward requests. (3) An ``effect_law`` may omit ``handlers``;
it is then a local theory of its instance, checked against every handler
installed for it. (4) A ``scoped_operation`` may omit ``body_effects``; its
instance's operations are then higher-order and every request to it is
elaborated by the named elaborator. (5) The kernel refuses a module in
which two shots of a multi-shot clause can each resume one one-shot clause
(control-flow linearity).

Hop kind: identity. No grammar rule changed. ``effect_law``'s and
``scoped_operation``'s option blocks already parsed any option set; a law
without ``handlers`` and a scoped operation without ``body_effects`` were
parse-time refusals at v0.72.0, so no v0.72.0 file contains one. The
linearity rule refuses only modules that could resume a one-shot
resumption twice, which the reference machine already refused when that
happened; compiling every tracked ``.qvr`` file finds no such module. Tunneling changes the
meaning only of a handler installed around a call or application whose row
reaches its instance through an open tail that is not stated to lack it,
which needs a function-typed value parameter; v0.72.0 had none, so every
v0.72.0 file keeps its meaning.

Probe: effect, instance, handler (with parameters, options, grades and a
return clause), a computation with ``with instance`` and ``handle``, an
open row with ``lacks``, and an ``effect_law`` with ``handlers`` parse at
v0.72.0 and at HEAD to identical trees and pass through the hop unchanged.
Requests (``perform i.op(...)``) are reshaped by the modules feature and
probed there.

Keywords: none.

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

_DECLARATIONS = b"""effect State[S : Type]
    get : Unit -> S
    put : S -> Unit

instance left : State[Int]

handler cell[S : Type, A : Type] for State[S] : A -> A with (s : S) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    get resumes 1 =>
        resume(s)
    put(v : S) resumes 1 =>
        resume() with (v)
"""

_SCOPED = b"""effect Robust
    shrink : Real -> Real

handler half_weight for Robust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shrink(x : Real) resumes omega =>
        let first <- resume(0.5 * x)
        let second <- resume(x)
        return first + second

define nothing(x : Real) : Real !{} =
    return x

define scoped(x : Real) : Real !{} =
    with instance robust : Robust in
        handle robust with half_weight in
            nothing(x)
"""

_OPEN_ROW = b"""effect Robust
    shrink : Real -> Real

instance robust : Robust

define polymorphic(x : Real) : Real !{robust | rho lacks robust} =
    return x
"""

_LAW = b"""effect ReadOnly
    read_value : Unit -> Bool

instance reader : ReadOnly

handler fixed for ReadOnly : Bool -> Bool with (current : Bool) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    read_value resumes 1 =>
        resume(current)

define left_side() : Bool !{} =
    return true

define right_side() : Bool !{} =
    return true

effect_law same_read [instance=reader, operations=[read_value], left=left_side, right=right_side, handlers=[fixed]]
"""

FEATURE = Feature(
    name="effect_boundaries",
    vertex_collectors={},
    file_collectors=(),
    source_rule_coverage=frozenset(),
    probes=(
        IdentityProbe(name="effect-handler-declarations", source=_DECLARATIONS),
        IdentityProbe(name="scoped-instance-and-handle", source=_SCOPED),
        IdentityProbe(name="open-row-with-lacks", source=_OPEN_ROW),
        IdentityProbe(name="effect-law-with-handlers", source=_LAW),
    ),
    rewrites=(),
    cuts=(),
    keywords=(),
)
