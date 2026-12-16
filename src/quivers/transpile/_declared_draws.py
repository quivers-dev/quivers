"""Draws from distribution families a module declares, as target statements.

A ``distribution`` declaration gives its density as the pure member
computation ``log_density``. No target knows the family by name, so the
plan states a draw from one through the statements every target already
has:

* an observation is a score of the declared log density at the observed
  value, summed over the observation's positions;
* a latent draw is a draw from a base law on the declared support, read
  off [`BASE_LAWS`][quivers.transpile._declared_draws.BASE_LAWS], and a
  score of the declared log density less the base law's, so the joint
  density at the draw is the declared density.

The log density is the member's body inlined at the draw's arguments, its
bindings substituted into its result, so the scored expression reads only
the program's own names and each target renders it as it renders any
pure expression over them. A target that has no statement for a user log
density, or no form for the inlined expression, refuses the draw as it
refuses that expression.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.continuous.declared_laws import support_constraint
from quivers.qiec.declared_families import DeclaredFamily
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.terms import DistributionValue, LiteralValue, Local, Value
from quivers.qiec.types import REAL
from quivers.transpile._api import UnsupportedConstruct
from quivers.transpile._pure_calls import (
    Callees,
    _LetFloater,
    pure_call_bindings,
    replace_locals,
)
from quivers.transpile._pushforwards import apply
from quivers.transpile.ir import IRNativeLaw, from_constraint
from quivers.transpile.qiec_ir import IRQiecModule


class BaseLaw(ValueModel):
    """The registered law a latent declared draw is drawn from before its score.

    Parameters
    ----------
    family : str
        The registered family.
    arguments : tuple[tuple[str, float], ...]
        Its arguments, by name.
    log_density : Callable[[Value], Value]
        Its log density at a point.
    """

    family: str
    arguments: tuple[tuple[str, float], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    log_density: Callable[[Value], Value] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


def _real(number: float) -> LiteralValue:
    """A real literal.

    Parameters
    ----------
    number : float
        The number.

    Returns
    -------
    LiteralValue
        The literal.
    """
    return LiteralValue(value=number, type=REAL)


def _standard_normal(point: Value) -> Value:
    """The standard normal log density, ``-x^2 / 2 - log(2 pi) / 2``.

    Parameters
    ----------
    point : Value
        The point.

    Returns
    -------
    Value
        The log density.
    """
    return apply(
        "sub_real",
        apply("mul_real", _real(-0.5), apply("mul_real", point, point)),
        _real(0.9189385332046727),
    )


def _standard_exponential(point: Value) -> Value:
    """The unit-rate exponential log density on the positive reals, ``-x``.

    Parameters
    ----------
    point : Value
        The point.

    Returns
    -------
    Value
        The log density.
    """
    return apply("neg_real", point)


def _standard_uniform(point: Value) -> Value:
    """The uniform log density on the unit interval, zero at every point.

    Parameters
    ----------
    point : Value
        The point; the density reads it so it carries the point's axes.

    Returns
    -------
    Value
        Zero, shaped as the point.
    """
    return apply("mul_real", _real(0.0), point)


BASE_LAWS: Mapping[str, BaseLaw] = {
    "real": BaseLaw(
        family="Normal",
        arguments=(("loc", 0.0), ("scale", 1.0)),
        log_density=_standard_normal,
    ),
    "positive": BaseLaw(
        family="Exponential",
        arguments=(("rate", 1.0),),
        log_density=_standard_exponential,
    ),
    "unit_interval": BaseLaw(
        family="Uniform",
        arguments=(("low", 0.0), ("high", 1.0)),
        log_density=_standard_uniform,
    ),
}
"""The base law of a latent declared draw, by the declared support.

Each base law is positive on the whole support, so the declared density
over it is a finite weight wherever the declared density is."""


def declared_family(module: QiecModule, name: str) -> DeclaredFamily | None:
    """The family a module declares under a name.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The family's name.

    Returns
    -------
    DeclaredFamily | None
        The declaration, or ``None`` when the module declares no family of
        the name.
    """
    return next((item for item in module.declared_families if item.name == name), None)


def _member(module: QiecModule, family: DeclaredFamily, role: str) -> NamedComputation:
    """The computation of one member of a declared family.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    family : DeclaredFamily
        The declaration.
    role : str
        The member's role.

    Returns
    -------
    NamedComputation
        The member's computation.
    """
    identity = family.member(role)
    return next(item for item in module.computations if item.id == identity)


def native_declared_law(
    module: IRQiecModule, family: DeclaredFamily, target: str
) -> IRNativeLaw:
    """Read the checked computations that implement a declared law.

    Parameters
    ----------
    module : IRQiecModule
        The module's structural IR.
    family : DeclaredFamily
        The declaration owning the computations.
    target : str
        The requesting target, for capability diagnostics.

    Returns
    -------
    IRNativeLaw
        Its density, optional sampler, and intrinsic ranks.

    Raises
    ------
    UnsupportedConstruct
        If the target needs concrete static arguments for this law.
    """
    if family.telescope:
        raise UnsupportedConstruct(
            f"qvr-{target}", [f"declared-law:static-binders:{family.name}"]
        )
    members = {
        computation.id.digest: computation for computation in module.computations
    }
    density = family.member("log_density")
    assert density is not None
    sampler = family.member("sample")
    return IRNativeLaw(
        density=members[density.digest],
        support=from_constraint(support_constraint(family.contract.support)),
        sampler=None if sampler is None else members[sampler.digest],
        parameter_ranks=tuple(
            parameter.rank for parameter in family.contract.parameters
        ),
        event_rank=family.contract.event_rank,
    )


def declared_log_density(
    module: QiecModule,
    family: DeclaredFamily,
    distribution: DistributionValue,
    point: Value,
    floater: _LetFloater,
    callees: Callees,
    target: str,
) -> Value:
    """The declared log density at a point, as one pure value.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    family : DeclaredFamily
        The declaration.
    distribution : DistributionValue
        The construction drawn from.
    point : Value
        The point scored.
    floater : _LetFloater
        The plan's floater, which names the member body's bindings.
    callees : Callees
        The module's computations.
    target : str
        The target, for diagnostics.

    Returns
    -------
    Value
        The member's body at the arguments and the point, its bindings
        substituted into its result.

    Raises
    ------
    UnsupportedConstruct
        If the family binds static extents, or its ``log_density`` is not
        a chain of pure bindings.
    """
    if family.telescope:
        raise UnsupportedConstruct(
            f"qvr-{target}",
            [f"declared-law:static-binders:{family.name}"],
        )
    arguments = dict(distribution.arguments)
    found = pure_call_bindings(
        _member(module, family, "log_density"),
        (*(arguments[name] for name in family.contract.parameter_names), point),
        REAL,
        floater,
        callees,
    )
    if found is None:
        raise UnsupportedConstruct(
            f"qvr-{target}",
            [f"declared-law:log-density:{family.name}"],
        )
    hoisted, result = found
    replacements: dict[Local, Value] = {}
    for binding in hoisted:
        replacements[binding.binder] = replace_locals(binding.value, replacements)
    return replace_locals(result, replacements)


__all__ = [
    "BASE_LAWS",
    "BaseLaw",
    "declared_family",
    "declared_log_density",
    "native_declared_law",
]
