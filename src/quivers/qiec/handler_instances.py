"""A handler generic in its static parameters, at one instantiation.

A handler declared ``handler h[T1, ..., Tn] for E[P1, ..., Pm]`` abstracts
over the binders ``T1, ..., Tn``. Where it is installed for an instance
``i : E[Q1, ..., Qm]`` the binders are fixed. Those that occur in the
handled effect application are fixed by first-order matching of each
``Pj`` against ``Qj``. Those that occur only in the handler's answer type
are fixed by matching its input type against the type of the computation
it handles. A handler that is generic in its answer type cannot inspect a
value of that type, so it acts alike at every answer type, and any one
instantiation of the answer binders checks all of them.

`substitute_handler` applies a substitution to every part of a handler, and
`instantiate_handler` does so for a saturating list of static arguments.
`handler_at_instance` solves the arguments
for one instance and one handled answer type, and refuses a handler whose
effect application is not an instance of the instance's.
"""

from __future__ import annotations

from quivers.qiec.effects import HandlerDef
from quivers.qiec.identifiers import HandlerId
from quivers.qiec.kinds import Telescope
from quivers.qiec.substitution import (
    StaticSubstitution,
    instantiate_telescope,
    substitute_computation,
    substitute_effect,
    substitute_row,
    substitute_type,
)
from quivers.qiec.terms import Local
from quivers.qiec.types import (
    EffectRef,
    EffectVariable,
    FunctionType,
    IndexVariable,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    TypeVariable,
    render_static,
)


class HandlerInstantiationError(ValueError):
    """A handler cannot be instantiated at the instance it is held to."""


def substitute_handler(
    definition: HandlerDef, substitution: StaticSubstitution, telescope: Telescope
) -> HandlerDef:
    """Apply a static substitution to every part of a handler.

    Parameters
    ----------
    definition : HandlerDef
        The declared handler.
    substitution : StaticSubstitution
        The replacement of some of its binders or open effect rows.
    telescope : Telescope
        The binders the result abstracts over.

    Returns
    -------
    HandlerDef
        The handler over ``telescope``, with its interface, input, output,
        introduced row, parameters, clause parameters and bodies, and
        return clause substituted.
    """
    return_clause = definition.return_clause
    return definition.with_(
        effect=substitute_effect(definition.effect, substitution),
        clauses=tuple(
            clause.with_(
                parameters=tuple(
                    Local(
                        name=local.name,
                        type=substitute_type(local.type, substitution),
                    )
                    for local in clause.parameters
                ),
                body=(
                    None
                    if clause.body is None
                    else substitute_computation(clause.body, substitution)
                ),
            )
            for clause in definition.clauses
        ),
        input_type=substitute_type(definition.input_type, substitution),
        output_type=substitute_type(definition.output_type, substitution),
        introduced=substitute_row(definition.introduced, substitution),
        parameters=tuple(
            Local(name=local.name, type=substitute_type(local.type, substitution))
            for local in definition.parameters
        ),
        telescope=telescope,
        return_clause=(
            None
            if return_clause is None
            else return_clause.with_(
                binder=Local(
                    name=return_clause.binder.name,
                    type=substitute_type(return_clause.binder.type, substitution),
                ),
                body=substitute_computation(return_clause.body, substitution),
            )
        ),
    )


def instantiate_handler(
    definition: HandlerDef, arguments: tuple[StaticArgument, ...]
) -> HandlerDef:
    """Substitute static arguments for a handler's telescope throughout.

    Parameters
    ----------
    definition : HandlerDef
        The declared handler.
    arguments : tuple[StaticArgument, ...]
        One argument per binder of its telescope.

    Returns
    -------
    HandlerDef
        The handler with its interface, input, output, introduced row,
        parameters, clause parameters and bodies, and return clause
        substituted, and an empty telescope; the declaration itself when
        its telescope is empty.

    Raises
    ------
    TypeError
        If an argument is of the wrong static class for its binder.
    ValueError
        If the arguments do not saturate the telescope, or are ill-kinded.
    """
    substitution = instantiate_telescope(definition.telescope, arguments)
    if not definition.telescope:
        return definition
    return substitute_handler(definition, substitution, ())


def _binder_variable(term: StaticArgument, binders: frozenset[str]) -> str | None:
    """The binder a static term is a bare occurrence of, if any.

    Parameters
    ----------
    term : StaticArgument
        The term.
    binders : frozenset[str]
        The names of the telescope's binders.

    Returns
    -------
    str or None
        The binder's name for a type, index, or effect variable that names
        a binder and is not rigid, and ``None`` otherwise.
    """
    if (
        isinstance(term, TypeVariable | IndexVariable | EffectVariable)
        and term.identity is None
        and term.name in binders
    ):
        return term.name
    return None


def _match(
    pattern: StaticArgument,
    target: StaticArgument,
    binders: frozenset[str],
    solved: dict[str, StaticArgument],
) -> bool:
    """First-order match of a static term against a closed one.

    Parameters
    ----------
    pattern : StaticArgument
        A term of the handler's declaration, which may name binders.
    target : StaticArgument
        The term it must equal.
    binders : frozenset[str]
        The names a match may fix.
    solved : dict[str, StaticArgument]
        The binders fixed so far, extended in place.

    Returns
    -------
    bool
        Whether the pattern equals the target under one extension of
        ``solved``.
    """
    name = _binder_variable(pattern, binders)
    if name is not None:
        if name in solved:
            return solved[name] == target
        solved[name] = target
        return True
    if isinstance(pattern, TypeApplication) and isinstance(target, TypeApplication):
        return (
            pattern.constructor == target.constructor
            and len(pattern.arguments) == len(target.arguments)
            and all(
                _match(left, right, binders, solved)
                for left, right in zip(pattern.arguments, target.arguments, strict=True)
            )
        )
    if isinstance(pattern, EffectRef) and isinstance(target, EffectRef):
        return (
            pattern.id == target.id
            and len(pattern.arguments) == len(target.arguments)
            and all(
                _match(left, right, binders, solved)
                for left, right in zip(pattern.arguments, target.arguments, strict=True)
            )
        )
    if isinstance(pattern, FunctionType) and isinstance(target, FunctionType):
        return (
            _match(pattern.parameter, target.parameter, binders, solved)
            and _match(pattern.result, target.result, binders, solved)
            and pattern.effects == target.effects
        )
    return pattern == target


def handles_instance(handler: HandlerDef, effect: EffectRef) -> bool:
    """Whether a handler's effect application has an instance's as an instance.

    Parameters
    ----------
    handler : HandlerDef
        The handler.
    effect : EffectRef
        The instance's closed effect application.

    Returns
    -------
    bool
        True when the handler's binders can be fixed so that its effect
        application is the instance's.
    """
    binders = frozenset(binder.name for binder in handler.telescope)
    return _match(handler.effect, effect, binders, {})


def handler_at_instance(
    handler: HandlerDef, effect: EffectRef, answer: TypeExpr
) -> HandlerDef:
    """Instantiate a handler at an instance and a handled answer type.

    Parameters
    ----------
    handler : HandlerDef
        The handler, generic or not.
    effect : EffectRef
        The closed effect application of the instance it handles.
    answer : TypeExpr
        The type of the computation it handles; binders that occur only in
        the handler's answer type are fixed by it.

    Returns
    -------
    HandlerDef
        The handler itself when its telescope is empty, otherwise its
        instantiation under a derived identity, with an empty telescope.

    Raises
    ------
    HandlerInstantiationError
        If the handler's effect application is not an instance of
        ``effect``, or a binder is fixed by neither the effect application
        nor the answer type.
    """
    if not handler.telescope:
        return handler
    binders = frozenset(binder.name for binder in handler.telescope)
    solved: dict[str, StaticArgument] = {}
    if not _match(handler.effect, effect, binders, solved):
        raise HandlerInstantiationError(
            f"handler `{handler.name}` handles {render_static(handler.effect)}, "
            f"which has no instantiation at the instance's "
            f"{render_static(effect)}"
        )
    answers = dict(solved)
    if _match(handler.input_type, answer, binders, answers):
        solved = answers
    unsolved = tuple(
        binder.name for binder in handler.telescope if binder.name not in solved
    )
    if unsolved:
        raise HandlerInstantiationError(
            f"handler `{handler.name}` at {render_static(effect)} leaves "
            f"{', '.join(f'`{name}`' for name in unsolved)} fixed by neither "
            "the effect application nor the handled answer type"
        )
    arguments = tuple(solved[binder.name] for binder in handler.telescope)
    instantiated = instantiate_handler(handler, arguments)
    return instantiated.with_(
        id=HandlerId.derive(
            "handler-instance",
            str(handler.id),
            *(render_static(argument) for argument in arguments),
        ),
        name=f"{handler.name}[{', '.join(render_static(a) for a in arguments)}]",
    )


__all__: list[str] = []
