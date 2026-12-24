"""Checked density and sampler computations for target-native pushforwards."""

from __future__ import annotations

from collections.abc import Mapping

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.continuous.declared_laws import support_constraint
from quivers.qiec.bijectors import BijectorContract, registered_bijectors
from quivers.qiec.builtins import RANDOM, RANDOM_SAMPLE
from quivers.qiec.canonical import (
    LOG_WEIGHT,
    sampleable_type,
    site_type,
    tensor_shape,
    tensor_type,
)
from quivers.qiec.effects import ComputationType, EffectRequest, EffectRow
from quivers.qiec.families import DistributionFamily, FamilyParameter, SupportKind
from quivers.qiec.identifiers import ComputationId, SiteProvenance
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.terms import (
    BijectorValue,
    Bind,
    Call,
    Computation,
    DistributionValue,
    Local,
    LogDensity,
    Perform,
    PlateShape,
    Return,
    SiteValue,
    Value,
    Var,
)
from quivers.qiec.types import BOOL, REAL
from quivers.transpile._api import UnsupportedConstruct
from quivers.transpile._declared_draws import declared_family, declared_log_density
from quivers.transpile._pure_calls import Callees, _LetFloater, _value_type
from quivers.transpile._pushforwards import (
    _real,
    apply,
    chain_forward,
    chain_inverse,
    link_maps,
    pushforward_parts,
)
from quivers.transpile.ir import IRNativeLaw, from_constraint
from quivers.transpile.qiec_ir import IRQiecNamedComputation, _convert


class NativePushforward(ValueModel):
    """A closed law and the program values fed to its parameters."""

    law: IRNativeLaw
    arguments: tuple[Value, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def _parameters(
    supplied: tuple[tuple[str, Value], ...],
    declared: tuple[FamilyParameter, ...],
    inputs: list[Value],
    locals_: list[Local],
    ranks: list[int],
) -> tuple[tuple[str, Value], ...]:
    """Replace applied arguments by one draw's formal parameters.

    Parameters
    ----------
    supplied : tuple[tuple[str, Value], ...]
        Arguments of the base distribution or of one bijection.
    declared : tuple[FamilyParameter, ...]
        Its contract's parameter declarations.
    inputs : list[Value]
        Accumulates the actual arguments at the outer site.
    locals_ : list[Local]
        Accumulates the corresponding formal parameters.
    ranks : list[int]
        Accumulates their intrinsic ranks.

    Returns
    -------
    tuple[tuple[str, Value], ...]
        The same construction's arguments, now scoped to the helper.
    """
    by_name = {parameter.name: parameter for parameter in declared}
    formal: list[tuple[str, Value]] = []
    for name, actual in supplied:
        rank = by_name[name].rank
        type_ = _value_type(actual)
        split = tensor_shape(type_)
        if split is not None:
            element, dimensions = split
            type_ = tensor_type(element, dimensions[-rank:]) if rank else element
        local = Local(name=f"parameter_{len(locals_)}", type=type_)
        inputs.append(actual)
        locals_.append(local)
        ranks.append(rank)
        formal.append((name, Var(local=local)))
    return tuple(formal)


def _contract(module: QiecModule, link: BijectorValue) -> BijectorContract:
    """The checked contract of a pushforward's link.

    Parameters
    ----------
    module : QiecModule
        The module that can declare a bijector of its own.
    link : BijectorValue
        One application of the bijector.

    Returns
    -------
    BijectorContract
        The contract used to check the application.
    """
    declared = next(
        (
            item.contract
            for item in module.declared_bijectors
            if item.name == link.bijector
        ),
        None,
    )
    return (
        registered_bijectors()[link.bijector].contract if declared is None else declared
    )


def _range_guards(support: SupportKind, point: Value) -> tuple[Value, ...]:
    """The scalar tests an inverse map needs before it reads a point.

    Parameters
    ----------
    support : SupportKind
        The real-valued range the current point must lie in.
    point : Value
        The point to compare to its boundaries.

    Returns
    -------
    tuple[Value, ...]
        The nontrivial conditions, in boundary order.
    """
    if support == "positive":
        return (apply("gt_real", point, _real(0.0)).with_(result_type=BOOL),)
    if support == "unit_interval":
        return (
            apply("gt_real", point, _real(0.0)).with_(result_type=BOOL),
            apply("lt_real", point, _real(1.0)).with_(result_type=BOOL),
        )
    return ()


def native_pushforward_law(
    module: QiecModule,
    families: Mapping[str, DistributionFamily],
    base: DistributionValue,
    links: tuple[BijectorValue, ...],
    distribution: DistributionValue,
    name: str,
    floater: _LetFloater,
    callees: Callees,
    target: str,
) -> NativePushforward:
    """Close a scalar pushforward's sampler and change-of-variables rule.

    The outer site supplies the base and bijector arguments as parameters.
    The density reads the inverse image and its inverse Jacobian. The
    sampler draws the base law and returns the forward image.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    families : Mapping[str, DistributionFamily]
        Its registered and declared family contracts.
    base : DistributionValue
        The checked construction of the immediately enclosed law.
    links : tuple[BijectorValue, ...]
        The bijections in forward order.
    distribution : DistributionValue
        The construction of the outer pushforward.
    name : str
        The unique name of this law within the entry point.
    floater : _LetFloater
        The entry point's allocator of fresh expression locals.
    callees : Callees
        The checked bodies a bijector's member may call.
    target : str
        The target, for capability diagnoses.

    Returns
    -------
    NativePushforward
        The closed computations and their actual arguments.

    Raises
    ------
    UnsupportedConstruct
        If the scalar bijector maps do not describe the base's event,
        or the checked module supplies no random instance for a draw.
    """
    while (parts := pushforward_parts(base, families)) is not None:
        base, inner = parts
        links = (*inner, *links)
    contracts = tuple(_contract(module, link) for link in links)
    for link, contract in zip(links, contracts, strict=True):
        if contract.event_rank:
            raise UnsupportedConstruct(
                f"qvr-{target}", [f"pushforward:event-bijector:{link.bijector}"]
            )
    base_contract = families[base.name]
    if base_contract.event_rank or base_contract.support in {
        "boolean",
        "integer",
        "positive_integer",
        "nonnegative_integer",
    }:
        raise UnsupportedConstruct(
            f"qvr-{target}", [f"qiec:capability:law-base-event:{base.name}"]
        )
    inputs: list[Value] = []
    formals: list[Local] = []
    ranks: list[int] = []
    law = base.with_(
        arguments=_parameters(
            base.arguments, base_contract.parameters, inputs, formals, ranks
        ),
        result_type=sampleable_type(REAL),
        plate=PlateShape(),
    )
    formal_links = tuple(
        link.with_(
            arguments=_parameters(
                link.arguments, contract.parameters, inputs, formals, ranks
            )
        )
        for link, contract in zip(links, contracts, strict=True)
    )
    maps = tuple(
        link_maps(module, link, floater, callees, target) for link in formal_links
    )
    origin = distribution.origin
    point = Local(name="point", type=REAL)
    score_point = Var(local=point)
    preimage, adjustment = chain_inverse(maps, score_point)
    conditions: list[Value] = []
    intermediate: Value = score_point
    for link, contract, mapping in reversed(
        tuple(zip(formal_links, contracts, maps, strict=True))
    ):
        inverse_domain = contract.domain if link.inverted else contract.codomain
        conditions.extend(_range_guards(inverse_domain, intermediate))
        intermediate = mapping.inverse(intermediate)
    conditions.extend(_range_guards(base_contract.support, preimage))
    declared = declared_family(module, base.name)
    if declared is None:
        score: Value = LogDensity(sampleable=law, value=preimage, origin=origin)
        score_type = LOG_WEIGHT
    else:
        score = declared_log_density(
            module, declared, law, preimage, floater, callees, target
        )
        score_type = REAL

    density = NamedComputation(
        id=ComputationId.owned(module.module, name, "native-law", name, "density"),
        name=f"{name}_density",
        telescope=(),
        parameters=(*formals, point),
        body=Return(value=score),
        type=ComputationType(result=score_type, effects=EffectRow()),
        origin=origin,
    )
    jacobian = density.with_(
        id=ComputationId.owned(module.module, name, "native-law", name, "jacobian"),
        name=f"{name}_jacobian_value",
        body=Return(value=adjustment),
        type=ComputationType(result=REAL, effects=EffectRow()),
    )
    drawn = Local(name="base_draw", type=REAL)
    sampler: IRQiecNamedComputation | None = None
    declared_sampler = None if declared is None else declared.member("sample")
    if declared is None or declared_sampler is not None:
        if declared_sampler is None:
            entry = next(
                (
                    instance.entry
                    for instance in module.instances
                    if instance.entry.effect.id == RANDOM.id
                ),
                None,
            )
            if entry is None:
                raise UnsupportedConstruct(
                    f"qvr-{target}",
                    [f"qiec:capability:law-random-instance:{base.name}"],
                )
            effects = EffectRow(entries=(entry,))
            draw: Computation = Perform(
                request=EffectRequest(
                    instance=entry.instance,
                    effect=entry.effect,
                    operation=RANDOM_SAMPLE,
                    static_arguments=(REAL,),
                    arguments=(
                        SiteValue(label=name, result_type=site_type(REAL)),
                        law,
                    ),
                    result_type=REAL,
                    origin=SiteProvenance(origin=origin),
                )
            )
        else:
            member = next(
                item for item in module.computations if item.id == declared_sampler
            )
            effects = member.type.effects
            assert declared is not None
            supplied = dict(law.arguments)
            draw = Call(
                callee=member.id,
                name=member.name,
                static_arguments=(),
                arguments=tuple(
                    supplied[key] for key in declared.contract.parameter_names
                ),
                result_type=REAL,
                effects=effects,
                origin=SiteProvenance(origin=origin),
            )
        computation = NamedComputation(
            id=ComputationId.owned(module.module, name, "native-law", name, "sampler"),
            name=f"{name}_sampler",
            telescope=(),
            parameters=tuple(formals),
            body=Bind(
                binder=drawn,
                first=draw,
                then=Return(value=chain_forward(maps, Var(local=drawn))),
            ),
            type=ComputationType(result=REAL, effects=effects),
            origin=origin,
        )
        projected = _convert(computation)
        assert isinstance(projected, IRQiecNamedComputation)
        sampler = projected
    guards: list[IRQiecNamedComputation] = []
    for index, condition in enumerate(conditions):
        role = f"guard_{index}"
        guard = _convert(
            density.with_(
                id=ComputationId.owned(module.module, name, "native-law", name, role),
                name=f"{name}_{role}",
                body=Return(value=condition),
                type=ComputationType(result=BOOL, effects=EffectRow()),
            )
        )
        assert isinstance(guard, IRQiecNamedComputation)
        guards.append(guard)
    density_ir = _convert(density)
    jacobian_ir = _convert(jacobian)
    assert isinstance(density_ir, IRQiecNamedComputation)
    assert isinstance(jacobian_ir, IRQiecNamedComputation)
    endpoint = contracts[-1]
    support = endpoint.domain if links[-1].inverted else endpoint.codomain
    return NativePushforward(
        law=IRNativeLaw(
            density=density_ir,
            sampler=sampler,
            adjustment=jacobian_ir,
            guards=tuple(guards),
            support=from_constraint(support_constraint(support)),
            parameter_ranks=tuple(ranks),
            event_rank=0,
        ),
        arguments=tuple(inputs),
    )
