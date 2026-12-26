"""Desugar the members of ``distribution`` and ``bijector`` declarations.

Each member of a declaration is an ordinary computation of the module named
``Owner.member``, whose binders are the declaration's followed by its own
and whose parameters are the declaration's followed by its own. Writing the
members out this way lets every pass that lowers and checks computations
treat them as it treats any other; the declaration itself stays among the
statements, and the lowering records it as a module item naming those
computations.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    DistributionSpec,
    LetExprBinOp,
    LetExprCall,
    LetExprLiteral,
    LetExprUnaryOp,
    LetExprVar,
    QiecBijectorDecl,
    QiecCallComputation,
    QiecComputationDecl,
    QiecDistributionDecl,
    QiecIfComputation,
    QiecEffectBinder,
    QiecIndexBinder,
    QiecTypeBinder,
    QiecTypeName,
    Statement,
)
from quivers.dsl.ast_nodes._shared import OptionName
from quivers.qiec.abstract_families import hides_constructors
from quivers.qiec.bijectors import BijectorContract, find_bijector
from quivers.qiec.declared_bijectors import declared_bijector_entry
from quivers.qiec.declared_families import (
    DeclaredBijector,
    DeclaredFamily,
    DeclaredMember,
    declared_constraint,
    declared_contract,
    type_rank,
)
from quivers.qiec.families import FamilyParameter

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


def member_name(owner: str, role: str) -> str:
    """The computation name of a declaration's member.

    Parameters
    ----------
    owner : str
        The declaration's name.
    role : str
        The member's name, its role.

    Returns
    -------
    str
        ``owner.role``.
    """
    return f"{owner}.{role}"


def member_computations(
    declaration: QiecDistributionDecl | QiecBijectorDecl,
) -> tuple[QiecComputationDecl, ...]:
    """A declaration's members, written out as module computations.

    Parameters
    ----------
    declaration : QiecDistributionDecl | QiecBijectorDecl
        The declaration.

    Returns
    -------
    tuple[QiecComputationDecl, ...]
        One computation per member, named ``Owner.member``, taking the
        declaration's binders and parameters before its own.
    """
    # Score the atom in the same computation on every backend. The user's
    # density describes only finite points, so never evaluate it at infinity.
    extended = isinstance(declaration, QiecDistributionDecl) and any(
        option.key == "support"
        and isinstance(option.value, OptionName)
        and option.value.value == "extended_positive"
        for option in declaration.options
    )

    if extended and not any(item.name == "log_ccdf" for item in declaration.members):
        raise ValueError(
            f"extended_positive distribution {declaration.name!r} requires log_ccdf"
        )

    def expand(member: QiecComputationDecl) -> QiecComputationDecl:
        body = member.body
        if extended and member.name == "log_density" and len(member.parameters) == 1:
            arguments: list[QiecTypeName] = []
            for binder in declaration.binders:
                if not isinstance(
                    binder, QiecIndexBinder | QiecTypeBinder | QiecEffectBinder
                ):
                    raise TypeError(
                        f"unrecognized static binder {type(binder).__name__}"
                    )
                arguments.append(QiecTypeName(name=binder.name))
            point = LetExprVar(name=member.parameters[0].name)
            infinity = LetExprUnaryOp(
                op="-",
                operand=LetExprCall(
                    func="log", args=(LetExprLiteral(value=0.0, integral=False),)
                ),
            )
            body = QiecIfComputation(
                condition=LetExprBinOp(op="==", left=point, right=infinity),
                then=QiecCallComputation(
                    callee=member_name(declaration.name, "log_ccdf"),
                    static_arguments=tuple(arguments),
                    arguments=(
                        *(LetExprVar(name=p.name) for p in declaration.parameters),
                        point,
                    ),
                ),
                otherwise=body,
            )
        return member.with_(
            body=body,
            name=member_name(declaration.name, member.name),
            binders=(*declaration.binders, *member.binders),
            parameters=(*declaration.parameters, *member.parameters),
        )

    return tuple(expand(member) for member in declaration.members)


def with_declared_members(statements: Sequence[Statement]) -> tuple[Statement, ...]:
    """The statements with every declaration's members written out after it.

    Parameters
    ----------
    statements : Sequence[Statement]
        A module's statements, in source order.

    Returns
    -------
    tuple[Statement, ...]
        The same statements, each ``distribution`` or ``bijector``
        declaration followed by its member computations.
    """
    expanded: list[Statement] = []
    for statement in statements:
        expanded.append(statement)
        if isinstance(statement, QiecDistributionDecl | QiecBijectorDecl):
            expanded.extend(member_computations(statement))
    return tuple(expanded)


def sampler_names(statements: Sequence[Statement]) -> frozenset[str]:
    """The computations that are the samplers of declared distributions.

    The role of a sampler states what it may perform: draws on the module's
    ``Random`` instances. Its declared row is thus a bound, which a sampler
    that draws nothing, as a point mass's does, meets with a smaller one.

    Parameters
    ----------
    statements : Sequence[Statement]
        A module's statements.

    Returns
    -------
    frozenset[str]
        The name of each ``sample`` member's computation.
    """
    return frozenset(
        member_name(statement.name, member.name)
        for statement in statements
        if isinstance(statement, QiecDistributionDecl)
        for member in statement.members
        if member.name == "sample"
    )


def _options(
    declaration: QiecDistributionDecl | DistributionSpec | QiecBijectorDecl,
    keys: frozenset[str],
) -> dict[str, str]:
    """A declaration's options as names, refusing any it does not take.

    Parameters
    ----------
    declaration : QiecDistributionDecl | DistributionSpec | QiecBijectorDecl
        The declaration or specification.
    keys : frozenset[str]
        The option keys it takes: its supports and its parameters.

    Returns
    -------
    dict[str, str]
        Each option's value by key.

    Raises
    ------
    ValueError
        If a key is unknown or repeated, or a value is not a name.
    """
    options: dict[str, str] = {}
    for entry in declaration.options:
        if entry.key not in keys or entry.key in options:
            raise ValueError(
                f"{declaration.name!r} takes the options {', '.join(sorted(keys))} "
                f"once each, not {entry.key!r}"
            )
        if not isinstance(entry.value, OptionName):
            raise ValueError(
                f"option {entry.key!r} of {declaration.name!r} names a support or "
                "a constraint"
            )
        options[entry.key] = entry.value.value
    return options


def declare_laws(elaborator: _Elaborator) -> None:
    """Record every ``distribution`` and ``bijector`` declaration of a module.

    Runs once the computation signatures are declared, so the members'
    lowered types are known, and before the programs are, so a program
    can draw from a declared family. Each family's contract joins the
    elaborator's distribution families and its kernel registry.

    Parameters
    ----------
    elaborator : _Elaborator
        The module's elaborator.

    Raises
    ------
    QiecDiagnosticError
        If a member binds its own static binders, an option is unknown, a
        bijector has a registered bijector's name, or a contract is
        malformed.
    """
    for declaration in elaborator.statements:
        if not isinstance(declaration, QiecDistributionDecl | QiecBijectorDecl):
            continue
        if isinstance(declaration, QiecBijectorDecl) and find_bijector(
            declaration.name
        ):
            elaborator._fail(
                declaration,
                f"bijector {declaration.name!r} has the name of a registered bijector",
                code="qiec-declared-law",
            )
        if any(member.binders for member in declaration.members):
            elaborator._fail(
                declaration,
                f"the members of {declaration.name!r} take its binders and bind "
                "none of their own",
                code="qiec-declared-law",
            )
        signatures = {
            member.name: elaborator.computation_signatures[
                member_name(declaration.name, member.name)
            ]
            for member in declaration.members
        }
        if not signatures:
            elaborator._fail(
                declaration,
                f"{declaration.name!r} declares no members",
                code="qiec-declared-law",
            )
        first = next(iter(signatures.values()))
        telescope = first.telescope
        count = len(declaration.parameters)
        parameter_types = first.parameters[:count]
        names = tuple(parameter.name for parameter in declaration.parameters)
        members = tuple(
            DeclaredMember(role=role, computation=signature.id)
            for role, signature in signatures.items()
        )
        origin = elaborator._origin(
            declaration,
            (
                "distributions"
                if isinstance(declaration, QiecDistributionDecl)
                else "bijectors",
                declaration.name,
            ),
            "declaration",
        )
        try:
            if isinstance(declaration, QiecDistributionDecl):
                options = _options(declaration, frozenset({"support", *names}))
                value_type = elaborator._lower_type(declaration.result_type, telescope)
                contract = declared_contract(
                    declaration.name,
                    telescope,
                    tuple(
                        (name, type_, options.get(name))
                        for name, type_ in zip(names, parameter_types, strict=True)
                    ),
                    value_type,
                    options.get("support"),
                    abstract=frozenset(
                        family.type_constructor
                        for family in elaborator.families.values()
                        if hides_constructors(family)
                    ),
                )
                elaborator.declared_families.append(
                    DeclaredFamily(
                        contract=contract,
                        telescope=telescope,
                        parameter_types=parameter_types,
                        value_type=value_type,
                        members=members,
                        origin=origin,
                    )
                )
                elaborator.distribution_families[declaration.name] = contract
                elaborator.registry = elaborator.registry.with_(
                    distribution_families=(
                        *elaborator.registry.distribution_families,
                        contract,
                    )
                )
            else:
                options = _options(
                    declaration, frozenset({"domain", "codomain", *names})
                )
                domain = elaborator._lower_type(declaration.domain_type, telescope)
                bijector = DeclaredBijector(
                    contract=BijectorContract(
                        name=declaration.name,
                        parameters=tuple(
                            FamilyParameter(
                                name=name,
                                constraint=declared_constraint(
                                    declaration.name, name, type_, options.get(name)
                                ),
                                rank=type_rank(type_),
                            )
                            for name, type_ in zip(names, parameter_types, strict=True)
                        ),
                        domain=options.get("domain", "real"),
                        codomain=options.get("codomain", "real"),
                        event_rank=type_rank(domain),
                    ),
                    telescope=telescope,
                    parameter_types=parameter_types,
                    domain_type=domain,
                    codomain_type=elaborator._lower_type(
                        declaration.codomain_type, telescope
                    ),
                    members=members,
                    origin=origin,
                )
                elaborator.declared_bijectors.append(bijector)
                elaborator.registry = elaborator.registry.with_(
                    bijectors={
                        **elaborator.registry.bijectors,
                        bijector.name: declared_bijector_entry(None, bijector),
                    }
                )
        except (TypeError, ValueError, dx.ValidationError) as error:
            elaborator._fail(declaration, str(error), code="qiec-declared-law")
    for declaration in elaborator.statements:
        if isinstance(declaration, DistributionSpec):
            _match_contract(elaborator, declaration)


def _match_contract(elaborator: _Elaborator, spec: DistributionSpec) -> None:
    """Compare a specified header's contract with the one realizing it.

    An option a header omits stands for the whole carrier of the declared
    element, so a header that states the carrier agrees with one that omits
    the option.

    Parameters
    ----------
    elaborator : _Elaborator
        The module's elaborator, which holds the declared families.
    spec : DistributionSpec
        The specification, naming the distribution that realizes it.

    Raises
    ------
    QiecDiagnosticError
        If the header is malformed, or the support or a parameter's
        constraint differs.
    """
    if spec.realization is None:
        raise TypeError(f"specification {spec.name!r} names no distribution")
    telescope = elaborator._lower_telescope(spec.binders)
    names = tuple(parameter.name for parameter in spec.parameters)
    try:
        options = _options(spec, frozenset({"support", *names}))
        required = declared_contract(
            spec.name,
            telescope,
            tuple(
                (
                    parameter.name,
                    elaborator._lower_type(parameter.type_expr, telescope),
                    options.get(parameter.name),
                )
                for parameter in spec.parameters
            ),
            elaborator._lower_type(spec.result_type, telescope),
            options.get("support"),
            abstract=frozenset(
                family.type_constructor
                for family in elaborator.families.values()
                if hides_constructors(family)
            ),
        )
    except (TypeError, ValueError, dx.ValidationError) as error:
        elaborator._fail(spec, str(error), code="qiec-declared-law")
    actual = elaborator.distribution_families[spec.realization]
    differences = [
        f"its {what} is {found}, and the signature specifies {wanted}"
        for what, found, wanted in (
            ("support", actual.support, required.support),
            *(
                (f"constraint on {wanted.name!r}", found.constraint, wanted.constraint)
                for found, wanted in zip(
                    actual.parameters, required.parameters, strict=True
                )
            ),
        )
        if found != wanted
    ]
    if differences:
        elaborator._fail(spec, "; ".join(differences), code="qiec-declared-law")


__all__ = [
    "declare_laws",
    "member_computations",
    "member_name",
    "sampler_names",
    "with_declared_members",
]
