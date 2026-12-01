"""Views: theory morphisms whose domain's equations become obligations.

A ``view v : S -> T`` sends each sort of ``S`` to a sort of ``T`` and each
operation to an operation of ``T`` or to a term of ``T`` over the
operation's arguments. A symbol of ``S`` the view does not map goes to
itself when ``T`` includes the theory that declares it, which is an
identity of origin; any other unmapped symbol is refused. panproto checks
that the assignment is a theory morphism and, equation by equation, that
the image of each equation of ``S`` holds in ``T``.
"""

from __future__ import annotations

from collections.abc import Mapping

from quivers.gat import (
    Derivable,
    Discharged,
    MorphismRecord,
    ViewRefused,
    check_view,
)
from quivers.dsl.ast_nodes import ViewDecl
from quivers.dsl.theories.presentation import (
    operations_of,
    signature_of,
    sorts_of,
)
from quivers.dsl.theories.values import (
    CheckedView,
    Member,
    ObligationRecord,
    TheoryError,
    TheoryValue,
)
from quivers.structural.patterns import (
    Metavariable,
    MetaSort,
    PatternApplication,
    PatternArgument,
    PatternError,
    PatternSyntax,
    check_pattern_sorts,
    resolve,
)


def _render(
    pattern: PatternArgument,
    variables: Mapping[str, str],
    where: str,
    line: int,
    col: int,
) -> str:
    """Render a derived term, naming its variables as panproto does.

    Parameters
    ----------
    pattern : PatternArgument
        The checked term.
    variables : mapping of str to str
        Each written variable's panproto input name.
    where : str
        The mapping, for refusals.
    line, col : int
        Where the mapping is written.

    Returns
    -------
    str
        The term in panproto's term syntax.

    Raises
    ------
    TheoryError
        If the term is not first order.
    """
    if isinstance(pattern, PatternApplication):
        arguments = ", ".join(
            _render(a, variables, where, line, col) for a in pattern.args
        )
        return f"{pattern.op}({arguments})"
    if isinstance(pattern, Metavariable) and not pattern.args:
        return variables[pattern.name]
    raise TheoryError(
        f"{where}: the image of an operation is a term of the codomain's "
        "operations and the operation's arguments",
        line,
        col,
    )


def resolve_equation(
    value: TheoryValue, name: str, line: int, col: int, what: str
) -> Member:
    """The equation of a theory a source name refers to.

    Parameters
    ----------
    value : TheoryValue
        The theory.
    name : str
        The equation's local name, or its name qualified by its origin.
    line, col : int
        Where the name is written.
    what : str
        What refers to it, for refusals.

    Returns
    -------
    Member
        The equation.

    Raises
    ------
    TheoryError
        If no equation, or more than one, has that name.
    """
    exact = [m for m in value.members if m.kind == "eq" and m.name == name]
    if exact:
        return exact[0]
    local = [m for m in value.members if m.kind == "eq" and m.local == name]
    if len(local) == 1:
        return local[0]
    if not local:
        raise TheoryError(
            f"{what}: theory {value.name!r} has no equation {name!r}", line, col
        )
    raise TheoryError(
        f"{what}: {name!r} names several equations of theory {value.name!r}: "
        + ", ".join(m.name for m in local)
        + "; write one of these names",
        line,
        col,
    )


def _mapping_target_name(target: PatternSyntax) -> str | None:
    """The name a mapping's target is, when it is a bare name.

    Parameters
    ----------
    target : PatternSyntax
        The written target.

    Returns
    -------
    str or None
        The name, or ``None`` for a compound term.
    """
    return target.name if target.kind == "name" else None


def elaborate_view(
    decl: ViewDecl, domain: TheoryValue, codomain: TheoryValue
) -> CheckedView:
    """Check a view's signature and record what panproto finds of each equation.

    Parameters
    ----------
    decl : ViewDecl
        The declaration.
    domain : TheoryValue
        Its domain.
    codomain : TheoryValue
        Its codomain.

    Returns
    -------
    CheckedView
        The view. An obligation panproto discharges is ``"established"``,
        with its witness; any other is provisionally ``"assumed"``, with
        panproto's reason, and the theory layer decides whether the view
        may assume it.

    Raises
    ------
    TheoryError
        If a mapping names no symbol of the domain, maps a symbol twice, or
        has an ill-sorted image; a symbol is left unmapped with no identity
        of origin into the codomain; or panproto refuses the signature,
        located at the declaration.
    """
    view = f"view {decl.name!r}"
    domain_sorts = list(sorts_of(domain.theory))
    domain_ops = operations_of(domain.theory)
    codomain_sorts = set(sorts_of(codomain.theory))
    codomain_ops = operations_of(codomain.theory)
    signature = signature_of(codomain)
    sort_map: dict[str, str] = {}
    op_renames: dict[str, str] = {}
    derived: dict[str, str] = {}
    pending: list[tuple[str, PatternSyntax, tuple[str, ...], int, int]] = []
    for mapping in decl.mappings:
        source = mapping.source
        where = f"{view}, mapping of {source.name!r}"
        mapped = source.name
        if (
            mapped in sort_map
            or mapped in op_renames
            or mapped in derived
            or any(p[0] == mapped for p in pending)
        ):
            raise TheoryError(
                f"{view} maps {mapped!r} twice", mapping.line, mapping.col
            )
        if source.kind == "name" and mapped in domain_sorts:
            target = _mapping_target_name(mapping.target)
            if target is None or target not in codomain_sorts:
                raise TheoryError(
                    f"{where}: a sort is sent to a sort of {codomain.name!r}",
                    mapping.line,
                    mapping.col,
                )
            sort_map[mapped] = target
            continue
        if mapped not in domain_ops:
            raise TheoryError(
                f"{view}: {mapped!r} is not a sort or operation of {domain.name!r}",
                mapping.line,
                mapping.col,
            )
        arity = len(domain_ops[mapped][1])
        if source.kind == "name":
            target = _mapping_target_name(mapping.target)
            if target is not None and target in codomain_ops:
                op_renames[mapped] = target
                continue
            if arity:
                raise TheoryError(
                    f"{where}: an operation with arguments is sent to an operation "
                    f"of {codomain.name!r}, or written applied to variables, as in "
                    f"`{mapped}({', '.join(f'x{i}' for i in range(arity))}) => ...`",
                    mapping.line,
                    mapping.col,
                )
            pending.append((mapped, mapping.target, (), mapping.line, mapping.col))
            continue
        if source.kind != "apply" or any(a.kind != "name" for a in source.args):
            raise TheoryError(
                f"{where}: the source of a mapping is a name, or an operation applied "
                "to distinct variables",
                mapping.line,
                mapping.col,
            )
        variables = tuple(a.name for a in source.args)
        if len(variables) != arity or len(set(variables)) != arity:
            raise TheoryError(
                f"{where}: {mapped!r} takes {arity} arguments, written as "
                f"{arity} distinct variables",
                mapping.line,
                mapping.col,
            )
        pending.append((mapped, mapping.target, variables, mapping.line, mapping.col))
    for sort in domain_sorts:
        if sort in sort_map:
            continue
        member = domain.member("sort", sort)
        if (
            member is not None
            and codomain.reaches(member.origin)
            and sort in codomain_sorts
        ):
            sort_map[sort] = sort
            continue
        raise TheoryError(
            f"{view} does not map the sort {sort!r} of {domain.name!r}, and "
            f"{codomain.name!r} does not include the theory that declares it; "
            f"write `{sort} => ...`",
            decl.line,
            decl.col,
        )
    written = {p[0] for p in pending}
    for op in domain_ops:
        if op in op_renames or op in written:
            continue
        member = domain.member("op", op)
        if (
            member is not None
            and codomain.reaches(member.origin)
            and op in codomain_ops
        ):
            op_renames[op] = op
            continue
        raise TheoryError(
            f"{view} does not map the operation {op!r} of {domain.name!r}, and "
            f"{codomain.name!r} does not include the theory that declares it; "
            f"write `{op} => ...`",
            decl.line,
            decl.col,
        )
    for op, target, variables, m_line, m_col in pending:
        where = f"{view}, mapping of {op!r}"
        input_names, input_sorts, output = domain_ops[op]
        clash = [v for v in variables if v in codomain_ops]
        if clash:
            raise TheoryError(
                f"{where}: the variable {clash[0]!r} is also an operation of "
                f"{codomain.name!r}; choose another name",
                m_line,
                m_col,
            )
        metas = {
            v: MetaSort(arguments=(), result=sort_map[s])
            for v, s in zip(variables, input_sorts, strict=True)
        }
        try:
            pattern = resolve(target, signature)
            check_pattern_sorts(pattern, signature, (), sort_map[output], metas)
        except PatternError as error:
            raise TheoryError(f"{where}: {error}", m_line, m_col) from error
        unbound = sorted(set(metas) - set(variables))
        if unbound:
            raise TheoryError(
                f"{where}: {unbound[0]!r} is neither an argument of {op!r} nor an "
                f"operation of {codomain.name!r}",
                m_line,
                m_col,
            )
        derived[op] = _render(
            pattern,
            dict(zip(variables, input_names, strict=True)),
            where,
            m_line,
            m_col,
        )
    morphism = MorphismRecord(
        name=decl.name,
        domain=domain.theory.name,
        codomain=codomain.theory.name,
        sort_map=sort_map,
        op_renames=op_renames,
        derived_terms=derived,
    )
    try:
        checked = check_view(morphism, domain.theory, codomain.theory)
    except ViewRefused as error:
        raise TheoryError(
            f"{view} is not a theory morphism from {domain.name!r} to "
            f"{codomain.name!r}: {error.message}",
            decl.line,
            decl.col,
        ) from error
    obligations: list[ObligationRecord] = []
    for obligation in checked.obligations:
        member = domain.member("eq", obligation.equation)
        if member is None:
            raise TheoryError(
                f"{view}: panproto reports an obligation for {obligation.equation!r}, "
                f"which is not an equation of {domain.name!r}",
                decl.line,
                decl.col,
            )
        if isinstance(obligation, Discharged | Derivable):
            obligations.append(
                ObligationRecord(
                    equation=member,
                    lhs=obligation.lhs,
                    rhs=obligation.rhs,
                    image_lhs=obligation.image_lhs,
                    image_rhs=obligation.image_rhs,
                    status="established",
                    witness=obligation.witness,
                )
            )
        else:
            obligations.append(
                ObligationRecord(
                    equation=member,
                    lhs=obligation.lhs,
                    rhs=obligation.rhs,
                    image_lhs=obligation.image_lhs,
                    image_rhs=obligation.image_rhs,
                    status="assumed",
                    reason=obligation.reason,
                )
            )
    return CheckedView(
        name=decl.name,
        domain=domain.name,
        codomain=codomain.name,
        morphism=morphism,
        obligations=tuple(obligations),
        line=decl.line,
        col=decl.col,
    )


def inclusion_view(
    name: str, included: TheoryValue, value: TheoryValue
) -> MorphismRecord:
    """The inclusion of a theory into one that includes it, as a morphism.

    Parameters
    ----------
    name : str
        The morphism's name.
    included : TheoryValue
        The included theory.
    value : TheoryValue
        A theory that includes it, so that every symbol of ``included`` is a
        symbol of ``value`` of the same name and origin.

    Returns
    -------
    MorphismRecord
        The identity-on-names morphism.
    """
    return MorphismRecord(
        name=name,
        domain=included.theory.name,
        codomain=value.theory.name,
        sort_map={s: s for s in sorts_of(included.theory)},
        op_renames={o: o for o in operations_of(included.theory)},
    )


__all__ = ["elaborate_view", "inclusion_view", "resolve_equation"]
