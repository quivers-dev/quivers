"""Instantiating a program at a draw from it.

A draw from a program, ``let theta <- program sub(args)`` or
``let (u, v) <- program sub``, denotes the program's body run in place: the
callee's parameters take the draw's arguments, and its steps join the
caller's under names of the caller's own. The instantiation is a
substitution on the callee's source steps followed by an alpha-renaming
of every name the callee binds, which realises the categorical
substitution lemma (substituting actuals for formals commutes with
denotation up to renaming) and gives every draw of a program its own
latents.

The renaming follows one convention on every runtime: a local ``z`` of a
program drawn under the binder ``theta`` becomes ``theta$z``, and the
name the program returns becomes the binder itself, so ``let theta <- program
school_effects[School](0.6)`` binds ``theta`` to the returned value and
contributes the site ``theta$z``. A parenthesized pattern maps the
program's returned names onto its own positionally, and a single binder
taking a pair binds the pair of the renamed components. ``$`` is no
character of a source identifier, so a renamed name never collides with
one the source declares.

A standalone Python factory or define application specializes the program
without adding a calling scope. Its source addresses remain unchanged,
except where an actual argument requires capture-avoiding freshening;
calls inside the specialized body retain the convention above.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping
from typing import Literal

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    AxisSpec,
    CallStep,
    QiecAnnotatedValue,
    QiecBinder,
    QiecCaseBranch,
    QiecCaseMotive,
    QiecConstructorPattern,
    QiecConstructorValue,
    QiecIndexApplication,
    QiecIndexExpr,
    QiecIndexLiteral,
    QiecIndexName,
    QiecProductType,
    QiecStaticArgument,
    QiecSumType,
    QiecTypeExpr,
    QiecTypeName,
    QiecValueParameter,
    QiecIndexBinder,
    QiecTypeBinder,
    QiecEffectBinder,
    MorphismParam,
    DrawArg,
    DrawArgDist,
    DrawArgIndex,
    DrawArgList,
    DrawArgName,
    DrawArgNamed,
    DrawArgScalar,
    DrawArgValue,
    LetExprBinOp,
    LetExprFactor,
    LetExprLiteral,
    LetExprNode,
    LetExprTuple,
    LetExprVar,
    LetExprReduction,
    LetExprTabulation,
    LetStep,
    MarginalizeStep,
    ObjectExpr,
    ObjectOfType,
    ObjectCoproduct,
    ObjectSlash,
    ObjectEffectApply,
    ContinuousConstructor,
    DiscreteConstructor,
    ObjectParam,
    ObjectProduct,
    ObserveStep,
    OptionEntry,
    OptionName,
    OptionList,
    OptionNumber,
    OptionString,
    OptionValue,
    ProgramDecl,
    ProgramStep,
    ReturnStep,
    SampleStep,
    ScalarParam,
    ScoreStep,
    TypeName,
)
from quivers.qiec.names import member_name
from quivers.dsl.ast_nodes.program_steps import ApplyBinding
from quivers.dsl.emit import static_argument_to_source
from quivers.dsl.static_arguments import (
    StaticIndexError,
    rename_index,
    rename_static_argument,
    rename_template_statics,
    static_as_index,
)
from quivers.dsl.draw_value_calls import NotAValue, argument_expression
from quivers.dsl.modules.sites import SiteTies
from quivers.dsl.let_expr_traversal import (
    free_let_names,
    map_let_expr,
    substitute_let_expr,
)


def _is_standalone_application(program: ProgramDecl) -> bool:
    """Identify the compiler's transparent application wrapper.

    The reserved ``$`` separator cannot occur in an authored identifier.
    A standalone specialization keeps its source addresses; an invocation
    inside its body still introduces a fresh namespace.

    Parameters
    ----------
    program : ProgramDecl
        The enclosing compiler-generated or authored declaration.

    Returns
    -------
    bool
        Whether its reserved name marks a standalone specialization.
    """
    return program.name.startswith("__tmpl_apply$")


class TemplateError(Exception):
    """A draw's arguments or pattern do not fit the program drawn from.

    Parameters
    ----------
    message : str
        What does not fit.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class TemplateBindings(dx.Model):
    """What a draw's arguments substitute into the program drawn from.

    Parameters
    ----------
    objects : dict[str, str]
        The object each object parameter takes.
    values : dict[str, LetExprNode]
        The expression each runtime value parameter takes, and the name
        or number each input label the draw binds takes.
    morphisms : dict[str, str]
        The declared morphism each morphism parameter takes.
    statics : dict[str, QiecStaticArgument]
        The argument each dependent static binder takes, and the size a type
        in the body reads for an object parameter whose object has no
        extent of its own to write.
    """

    objects: dict[str, str]
    values: dict[str, LetExprNode]
    morphisms: dict[str, str]
    statics: dict[str, QiecStaticArgument] = {}


def static_program_parameters(
    template: ProgramDecl,
) -> tuple[QiecBinder | ObjectParam | MorphismParam, ...]:
    """Return static binders in authored telescope order."""
    return tuple(
        sorted(
            (
                *template.binders,
                *(
                    p
                    for p in template.type_params or ()
                    if isinstance(p, ObjectParam | MorphismParam)
                ),
            ),
            key=lambda parameter: (parameter.line, parameter.col),
        )
    )


def runtime_program_parameters(
    template: ProgramDecl,
) -> tuple[QiecValueParameter | ScalarParam, ...]:
    """Return typed runtime parameters without scalar metadata duplicates."""
    if template.value_parameters:
        return template.value_parameters
    return tuple(p for p in template.type_params or () if isinstance(p, ScalarParam))


def validate_program_application(
    template: ProgramDecl,
    arguments: tuple[DrawArg, ...],
    *,
    static_arguments: tuple[QiecStaticArgument, ...] = (),
) -> None:
    """Check each argument against the stage and kind of its parameter.

    A static argument is read by the binder it meets: an object or
    morphism parameter takes a name, an index binder a size (a literal, a
    name, or a sum or product of sizes), and a type binder a type, which
    holds no size where a type belongs.

    Parameters
    ----------
    template : ProgramDecl
        The program applied.
    arguments : tuple[DrawArg, ...]
        The runtime arguments, one per runtime parameter.
    static_arguments : tuple[QiecStaticArgument, ...]
        The static arguments, in the telescope's order.

    Raises
    ------
    TemplateError
        If a stage's arguments do not match its parameters in number, a
        static argument does not fit its binder's kind, or a runtime
        argument is passed by keyword.
    """
    statics = static_program_parameters(template)
    runtime = runtime_program_parameters(template)
    for stage, count, supplied in (
        ("static", len(statics), len(static_arguments)),
        ("runtime", len(runtime), len(arguments)),
    ):
        if supplied != count:
            raise TemplateError(
                f"program {template.name!r} takes {count} {stage} "
                f"argument(s); the {stage} application supplies {supplied}"
            )
    for parameter, argument in zip(statics, static_arguments, strict=True):
        _check_static_argument(parameter, argument)
    for argument in arguments:
        if isinstance(argument, DrawArgNamed):
            raise TemplateError(
                f"runtime parameters of program {template.name!r} are positional values"
            )


def _check_static_argument(
    parameter: QiecBinder | ObjectParam | MorphismParam,
    argument: QiecStaticArgument,
) -> None:
    """Check one static argument against the kind of its binder.

    Parameters
    ----------
    parameter : QiecBinder or ObjectParam or MorphismParam
        The static parameter.
    argument : QiecStaticArgument
        The argument written for it.

    Raises
    ------
    TemplateError
        If an object or morphism parameter is given anything but a name,
        an index binder something that is not a size, or a type binder a
        size.
    """
    written = static_argument_source(argument)
    if isinstance(parameter, ObjectParam | MorphismParam):
        if not isinstance(argument, QiecTypeName):
            role = (
                "an object"
                if isinstance(parameter, ObjectParam)
                else "a declared morphism"
            )
            raise TemplateError(
                f"static parameter {parameter.name!r} takes {role}, named, "
                f"not {written}"
            )
    elif isinstance(parameter, QiecIndexBinder):
        try:
            static_as_index(argument)
        except StaticIndexError:
            raise TemplateError(
                f"static index {parameter.name!r} takes a size, and {written} is a type"
            ) from None
    elif isinstance(parameter, QiecTypeBinder):
        size = _size_operand(argument)
        if size is not None:
            raise TemplateError(
                f"static type {parameter.name!r} takes a type, and {written} "
                f"holds the size {size.value}"
            )


def _size_operand(argument: QiecStaticArgument) -> QiecIndexLiteral | None:
    """The first size a static argument holds where a type belongs.

    Parameters
    ----------
    argument : QiecStaticArgument
        A static argument met by a type binder.

    Returns
    -------
    QiecIndexLiteral or None
        The argument itself when it is a literal, the first literal
        operand of a product or sum it builds, or None.
    """
    if isinstance(argument, QiecIndexLiteral):
        return argument
    if isinstance(argument, QiecProductType | QiecSumType):
        operands = (
            argument.components
            if isinstance(argument, QiecProductType)
            else argument.summands
        )
        for operand in operands:
            size = _size_operand(operand)
            if size is not None:
                return size
    return None


def static_argument_source(argument: QiecStaticArgument) -> str:
    """A static argument as written, in backticks, for a diagnostic.

    Parameters
    ----------
    argument : QiecStaticArgument
        The argument.

    Returns
    -------
    str
        Its source spelling.
    """
    return f"`{static_argument_to_source(argument)}`"


def static_size_expression(argument: QiecStaticArgument) -> LetExprNode:
    """A static argument met by an index binder, as the value it denotes.

    An index binder is in scope in the program's steps as a Nat value,
    so the size its argument writes becomes the expression of that value:
    a literal stays a literal, a name reads the name, and a sum or product
    adds or multiplies its operands as they are nested.

    Parameters
    ----------
    argument : QiecStaticArgument
        A static argument that `validate_program_application` admitted at
        an index binder.

    Returns
    -------
    LetExprNode
        The expression of the size.

    Raises
    ------
    TemplateError
        If the argument is not a size.
    """
    try:
        term = static_as_index(argument)
    except StaticIndexError as error:
        raise TemplateError(str(error)) from None
    return _index_expression(term)


def _index_expression(term: QiecIndexExpr) -> LetExprNode:
    """An index term built from sizes as the expression of its value.

    Parameters
    ----------
    term : QiecIndexExpr
        A literal, a name, or a nat_add or nat_mul of such terms.

    Returns
    -------
    LetExprNode
        The value expression.

    Raises
    ------
    TemplateError
        If the term applies another index constructor, which no static
        size argument does.
    """
    if isinstance(term, QiecIndexLiteral):
        return LetExprLiteral(
            value=term.value, integral=True, line=term.line, col=term.col
        )
    if isinstance(term, QiecIndexName):
        return LetExprVar(name=term.name, line=term.line, col=term.col)
    if (
        isinstance(term, QiecIndexApplication)
        and term.constructor in _SIZE_OPERATORS
        and len(term.arguments) == 2
    ):
        symbol = _SIZE_OPERATORS[term.constructor]
        left, right = (_index_expression(item) for item in term.arguments)
        if isinstance(left, LetExprLiteral) and isinstance(right, LetExprLiteral):
            # a closed size is the number it denotes, which a draw reads
            # wherever a number is written
            return LetExprLiteral(
                value=_SIZE_FOLDS[symbol](int(left.value), int(right.value)),
                integral=True,
                line=term.line,
                col=term.col,
            )
        return LetExprBinOp(
            op=symbol, left=left, right=right, line=term.line, col=term.col
        )
    raise TemplateError(
        f"line {term.line}, col {term.col}: a static size is a literal, a name, "
        "or a sum or product of them"
    )


_SIZE_OPERATORS: dict[str, Literal["+", "*"]] = {"nat_add": "+", "nat_mul": "*"}
"""The value operator of each size former."""

_SIZE_FOLDS: dict[Literal["+", "*"], Callable[[int, int], int]] = {
    "+": operator.add,
    "*": operator.mul,
}
"""The number each value operator gives two numbers."""


def draw_argument_expression(argument: DrawArg) -> LetExprNode:
    """Represent a value argument with the existing pure expression tree.

    Parameters
    ----------
    argument : DrawArg
        A number, a name, an indexed name, a list, or the call of a pure
        builtin.

    Returns
    -------
    LetExprNode
        The same value as an expression.

    Raises
    ------
    TemplateError
        If the argument is not a value, such as a nested distribution.
    """
    try:
        return argument_expression(argument)
    except NotAValue as error:
        raise TemplateError(
            f"a runtime program argument must be a value, not {argument.kind!r}: "
            f"{error}"
        ) from error


def template_bindings(
    template: ProgramDecl,
    arguments: tuple[DrawArg, ...],
    bound: Mapping[str, LetExprNode],
    *,
    static_arguments: tuple[QiecStaticArgument, ...] = (),
    labels: tuple[ApplyBinding, ...] = (),
) -> TemplateBindings:
    """Substitute separately checked static and runtime program arguments.

    The binding records syntax only. The caller checks declared runtime types
    in its typed context before executing the instantiated body.

    Parameters
    ----------
    template : ProgramDecl
        The program drawn from.
    arguments : tuple[DrawArg, ...]
        The runtime arguments, one per runtime parameter.
    bound : Mapping[str, LetExprNode]
        The expression a runtime argument naming a caller's binding reads.
    static_arguments : tuple[QiecStaticArgument, ...]
        The static arguments, in the telescope's order.
    labels : tuple[ApplyBinding, ...]
        The draw's bindings of the program's input labels: each free name
        the program's steps read is substituted by the name or number the
        draw binds it to.

    Returns
    -------
    TemplateBindings
        The substitution.

    Raises
    ------
    TemplateError
        If the arguments do not fit the parameters, a binding names a
        parameter of the program or a name its steps bind, or a binding
        names a label the program does not read.
    """
    validate_program_application(template, arguments, static_arguments=static_arguments)
    objects: dict[str, str] = {}
    values: dict[str, LetExprNode] = {}
    morphisms: dict[str, str] = {}
    statics: dict[str, QiecStaticArgument] = {}
    for parameter, argument in zip(
        static_program_parameters(template), static_arguments, strict=True
    ):
        if isinstance(parameter, ObjectParam | MorphismParam):
            assert isinstance(argument, QiecTypeName)
            target = objects if isinstance(parameter, ObjectParam) else morphisms
            target[parameter.name] = argument.name
        else:
            assert isinstance(
                parameter, QiecIndexBinder | QiecTypeBinder | QiecEffectBinder
            )
            statics[parameter.name] = argument
            if isinstance(parameter, QiecIndexBinder):
                values[parameter.name] = static_size_expression(argument)
    for parameter, argument in zip(
        runtime_program_parameters(template), arguments, strict=True
    ):
        expression = draw_argument_expression(argument)
        if isinstance(expression, LetExprVar) and expression.name in bound:
            expression = bound[expression.name]
        values[parameter.name] = expression
    body_bound = set(_bound_names(template.draws))
    for binding in labels:
        if (
            binding.label in values
            or binding.label in objects
            or (binding.label in morphisms)
        ):
            raise TemplateError(
                f"the step binds {binding.label!r}, which program "
                f"{template.name!r} takes as a parameter; pass it as an argument"
            )
        if binding.label in body_bound:
            raise TemplateError(
                f"the step binds {binding.label!r}, which program "
                f"{template.name!r} binds itself, so it is not an input label"
            )
        if not reads_name(template, binding.label):
            raise TemplateError(
                f"the step binds {binding.label!r}, which program "
                f"{template.name!r} does not read"
            )
        values[binding.label] = binding.value
    return TemplateBindings(
        objects=objects, values=values, morphisms=morphisms, statics=statics
    )


def program_locals(template: ProgramDecl) -> frozenset[str]:
    """The names a program's steps bind, marginalization scopes included.

    Parameters
    ----------
    template : ProgramDecl
        The program.

    Returns
    -------
    frozenset[str]
        Every name a step of the program binds.
    """
    return frozenset(_bound_names(template.draws))


_READ_MARKER = "$read"

INLINED_SEPARATOR = "$"
"""What joins a binder to a local of the program it inlines: ``x$z``.

No source identifier holds it, so an inlined local never shares a name with
one the caller writes."""
"""A name no source spells (``$`` is no identifier character), substituted
for a name to tell whether a program's steps read it."""


def inlined_member_name(program: str, bound: str, role: str) -> str:
    """The name of a computation a program's elaboration generates for a step.

    Parameters
    ----------
    program : str
        The program holding the step.
    bound : str
        The name the step binds, ``x$z`` for the step ``z`` of a program
        the binder ``x`` inlines.
    role : str
        What the computation is to the step.

    Returns
    -------
    str
        The member ``program.bound_role``, or ``program.x.z_role`` for an
        inlined step, one member per inlining.
    """
    *binders, local = bound.split(INLINED_SEPARATOR)
    return member_name(program, *binders, f"{local}_{role}")


def reads_name(template: ProgramDecl, name: str) -> bool:
    """Whether a program's steps read a name they neither bind nor take.

    The name is read when substituting another name for it changes the
    program's steps or what it returns: substitution reaches exactly the
    free occurrences, in every position a draw of the program renames.

    Parameters
    ----------
    template : ProgramDecl
        The program.
    name : str
        The name.

    Returns
    -------
    bool
        ``True`` when a step or the returned names read the name free.
    """
    plain = TemplateBindings(objects={}, values={}, morphisms={})
    marked = plain.with_(values={name: LetExprVar(name=_READ_MARKER)})
    if name in template.return_vars and name not in _bound_names(template.draws):
        return True
    if any(
        _rename_step(step, marked, {}) != _rename_step(step, plain, {})
        for step in template.draws
        if not isinstance(step, ReturnStep)
    ):
        return True
    terminal = template.return_computation
    return terminal is not None and _names_value(terminal, name)


def _names_value(node: dx.Model, name: str) -> bool:
    """Whether a terminal computation writes a value name.

    A pattern that binds the same name shadows it, so a name written is
    read, or shadowed at every occurrence.

    Parameters
    ----------
    node : dx.Model
        The computation, or a node of it.
    name : str
        The name.

    Returns
    -------
    bool
        ``True`` when a value of the computation is the name or a field of it.
    """
    if isinstance(node, LetExprVar):
        return node.name.partition(".")[0] == name
    children: list[dx.Model] = []
    for field in type(node).__field_specs__:
        value = getattr(node, field)
        children.extend(
            item
            for item in (value if isinstance(value, tuple) else (value,))
            if isinstance(item, dx.Model)
        )
    return any(_names_value(child, name) for child in children)


def specialize_program(
    program: ProgramDecl, sizes: Mapping[str, int], objects: Mapping[str, str]
) -> ProgramDecl:
    """A program at given values of some of its static size parameters.

    The substitution is the one a draw of the program applies
    (`_rename_step`), so a size reaches every position a draw's static
    argument reaches: the types and axes a step writes, the values it
    reads, and the statics it passes on. The parameters given leave the
    program's telescope and its names stay as written.

    Parameters
    ----------
    program : ProgramDecl
        The program.
    sizes : Mapping[str, int]
        The size of each ``Nat`` binder or ``FinSet`` parameter solved.
    objects : Mapping[str, str]
        The declared object that stands for a solved parameter where the
        program ranges over it. Every ``FinSet`` parameter has one; a
        ``Nat`` that no axis ranges over needs none and may be zero.

    Returns
    -------
    ProgramDecl
        The program over its remaining parameters.

    Raises
    ------
    TemplateError
        If a size stands where only a name fits.
    StaticIndexError
        If a size stands where a type is expected.
    """
    written = {
        binder.name: QiecIndexLiteral(value=sizes[binder.name])
        for binder in program.binders
        if isinstance(binder, QiecIndexBinder) and binder.name in sizes
    }
    bindings = TemplateBindings(
        objects=dict(objects),
        values={
            name: static_size_expression(argument) for name, argument in written.items()
        },
        morphisms={},
        statics=dict(written),
    )
    statics = written_statics(bindings)
    targets = _object_names(bindings)
    steps = tuple(_rename_step(step, bindings, {}) for step in program.draws)
    terminal = program.return_computation
    if terminal is not None:
        steps = (
            *steps,
            *(
                LetStep(name=name, value=value)
                for name, value in bindings.values.items()
                if _names_value(terminal, name)
            ),
        )
        terminal = terminal_at_statics(terminal, statics)
    parameters = tuple(
        parameter.with_(
            domain=_rename_object(parameter.domain, targets),
            codomain=_rename_object(parameter.codomain, targets),
        )
        if isinstance(parameter, MorphismParam)
        else parameter
        for parameter in program.type_params or ()
        if parameter.name not in sizes
    )
    return program.with_(
        binders=tuple(
            binder for binder in program.binders if binder.name not in written
        ),
        type_params=parameters or None,
        value_parameters=tuple(
            parameter.with_(
                type_expr=rename_static_argument(parameter.type_expr, statics)
            )
            for parameter in program.value_parameters
        ),
        domain=_rename_object(program.domain, targets),
        codomain=_rename_object(program.codomain, targets),
        draws=steps,
        return_value=None
        if program.return_value is None
        else _rename_expr(
            _rename_expr_statics(program.return_value, statics),
            targets,
            bindings.values,
            {},
        ),
        return_computation=terminal,
    )


def terminal_at_statics[N: dx.Model](
    node: N, statics: Mapping[str, QiecStaticArgument]
) -> N:
    """A terminal computation with the static names its types write replaced.

    Parameters
    ----------
    node : N
        The computation, or a node of it.
    statics : Mapping[str, QiecStaticArgument]
        The argument each static parameter takes.

    Returns
    -------
    N
        The node over the arguments. A static a pattern or a motive binds
        shadows a parameter of the same name in what it scopes over.

    Raises
    ------
    StaticIndexError
        If a size stands where a type is expected.
    """
    if isinstance(node, QiecTypeExpr):
        return rename_static_argument(node, statics)
    if isinstance(node, QiecIndexExpr):
        return rename_index(node, statics)
    if isinstance(node, LetExprNode):
        return _rename_expr_statics(node, statics)
    hidden: frozenset[str] = frozenset()
    if isinstance(node, QiecCaseMotive):
        hidden = frozenset(binder.name for binder in node.indices)
    elif isinstance(node, QiecCaseBranch):
        hidden = _pattern_statics(node.pattern)
    inner = {name: value for name, value in statics.items() if name not in hidden}
    changed = {}
    for field in type(node).__field_specs__:
        value = getattr(node, field)
        if isinstance(node, QiecConstructorPattern) and field == "static_binders":
            continue
        if isinstance(value, tuple):
            changed[field] = tuple(
                terminal_at_statics(item, inner) if isinstance(item, dx.Model) else item
                for item in value
            )
        elif isinstance(value, dx.Model):
            changed[field] = terminal_at_statics(value, inner)
    return node.with_(**changed)


def _pattern_statics(pattern: dx.Model) -> frozenset[str]:
    """The static names a pattern's constructors bind.

    Parameters
    ----------
    pattern : dx.Model
        The pattern, or a node of it.

    Returns
    -------
    frozenset[str]
        The names, nested patterns included.
    """
    found = (
        {binder.name for binder in pattern.static_binders}
        if isinstance(pattern, QiecConstructorPattern)
        else set()
    )
    for field in type(pattern).__field_specs__:
        value = getattr(pattern, field)
        for item in value if isinstance(value, tuple) else (value,):
            if isinstance(item, dx.Model):
                found |= _pattern_statics(item)
    return frozenset(found)


def instantiate_program(
    template: ProgramDecl,
    binders: tuple[str, ...],
    bindings: TemplateBindings,
    *,
    preserve_names: bool = False,
    shared: Mapping[str, str] | None = None,
) -> tuple[ProgramStep, ...]:
    """The steps a draw from a program runs in the caller.

    Parameters
    ----------
    template : ProgramDecl
        The program drawn from.
    binders : tuple[str, ...]
        The draw's pattern: one name, or one per returned name.
    bindings : TemplateBindings
        What the draw's arguments substitute for the program's
        parameters.
    preserve_names : bool
        Keep body addresses for a standalone specialization. Nested calls
        still instantiate under their own binding patterns.
    shared : Mapping[str, str] | None
        Sample sites of the program that are tied to a site the caller has
        already drawn, each mapped to the caller's name for it: the draw
        is not repeated and the program reads the caller's value.

    Returns
    -------
    tuple[ProgramStep, ...]
        The program's steps under the caller's names, without its
        return; a single binder taking a pair is bound to the pair of
        the renamed components as a final let. A program that ends in a
        computation has no step for it: the caller binds its result after
        these steps.

    Raises
    ------
    TemplateError
        If the pattern's arity is neither one nor the number of names
        the program returns.
    """
    returned = template.return_vars
    rename, aliases = template_renaming(
        template, binders, bindings, preserve_names=preserve_names, shared=shared
    )
    steps = tuple(
        _rename_step(step, bindings, rename)
        for step in template.draws
        if not isinstance(step, ReturnStep) and not _draws_shared(step, shared)
    )
    steps = (
        *steps,
        *(
            LetStep(
                name=binder,
                value=_rename_expr(
                    LetExprVar(name=name), bindings.objects, bindings.values, rename
                ),
            )
            for binder, name in aliases
            if template.return_computation is None
            and not (
                isinstance(bindings.values.get(name), LetExprVar)
                and bindings.values[name].name == binder
            )
        ),
    )
    if len(binders) == 1 and len(returned) != 1:
        steps = (
            *steps,
            LetStep(
                name=binders[0],
                value=LetExprTuple(
                    items=tuple(
                        _rename_expr(
                            LetExprVar(name=name),
                            bindings.objects,
                            bindings.values,
                            rename,
                        )
                        for name in returned
                    )
                ),
            ),
        )
    return steps


def sample_sites(template: ProgramDecl) -> tuple[str, ...]:
    """The sample sites a program's own steps draw, in step order.

    Parameters
    ----------
    template : ProgramDecl
        The program.

    Returns
    -------
    tuple[str, ...]
        The name of each step that samples one name from a distribution
        (a draw from another program contributes that program's sites
        under its own name, not one site of this program).
    """
    return tuple(
        step.vars[0]
        for step in template.draws
        if isinstance(step, SampleStep)
        and step.operation == "sample"
        and len(step.vars) == 1
    )


def _draws_shared(step: ProgramStep, shared: Mapping[str, str] | None) -> bool:
    return (
        bool(shared)
        and isinstance(step, SampleStep)
        and step.operation == "sample"
        and len(step.vars) == 1
        and step.vars[0] in (shared or {})
    )


def template_renaming(
    template: ProgramDecl,
    binders: tuple[str, ...],
    bindings: TemplateBindings,
    *,
    preserve_names: bool = False,
    shared: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """The caller's name of every name a drawn program binds.

    Parameters
    ----------
    template : ProgramDecl
        The program drawn from.
    binders : tuple[str, ...]
        The draw's pattern.
    bindings : TemplateBindings
        What the draw's arguments substitute for the program's parameters.
    preserve_names : bool
        Keep body addresses for a standalone specialization.
    shared : Mapping[str, str] | None
        Sample sites tied to sites the caller has drawn, with the caller's
        names for them.

    Returns
    -------
    tuple[dict[str, str], list[tuple[str, str]]]
        The renaming (each local ``z`` is ``x$z``, the returned name is the
        binder, a shared site is the caller's name for it) and the binders
        bound to a returned name by a final let.

    Raises
    ------
    TemplateError
        If the pattern's arity is neither one nor the number of returned
        names, or a shared name is not one of the program's sample sites.
    """
    sites = set(sample_sites(template))
    for name in shared or {}:
        if name not in sites:
            raise TemplateError(
                f"site {name!r} of program {template.name!r} is shared, but the "
                "program does not draw it from a distribution"
            )
    returned = template.return_vars
    body_bound = set(_bound_names(template.draws)) - bindings.values.keys()
    aliases: list[tuple[str, str]] = []
    prefix = "_".join(binders)
    actual_names = (
        {name for value in bindings.values.values() for name in free_let_names(value)}
        if preserve_names
        else set()
    )
    rename: dict[str, str] = dict(shared or {})
    if len(binders) == len(returned):
        for name, binder in zip(returned, binders, strict=True):
            if name in body_bound and name not in rename:
                rename[name] = binder
            else:
                aliases.append((binder, name))
    elif len(binders) != 1:
        raise TemplateError(
            f"pattern ({', '.join(binders)}) destructures {len(binders)} names, "
            f"but program {template.name!r} returns {len(returned)}"
        )
    for name in _bound_names(template.draws):
        if name not in bindings.values:
            rename.setdefault(
                name,
                name
                if preserve_names and name not in actual_names
                else f"{prefix}{INLINED_SEPARATOR}{name}",
            )
    return rename, aliases


def shared_sites(
    template: ProgramDecl,
    ties: SiteTies,
    drawn: dict[tuple[str, str], tuple[str, tuple[str, str]]],
) -> dict[str, str]:
    """The sites of a draw that read an earlier draw of a site they share.

    Parameters
    ----------
    template : ProgramDecl
        The program drawn from, under its flat-program name.
    ties : SiteTies
        The program's declared sharing.
    drawn : dict[tuple[str, str], tuple[str, tuple[str, str]]]
        The caller's draws so far, as `instantiate_tied` takes them.

    Returns
    -------
    dict[str, str]
        Each sample site of the program that a ``share`` ties to a site
        the caller has already drawn through another program site, mapped
        to the caller's name for that earlier draw.
    """
    keys = {name: ties.site(template.name, name) for name in sample_sites(template)}
    return {
        name: drawn[key][0]
        for name, key in keys.items()
        if key in drawn and drawn[key][1] != (template.name, name)
    }


def instantiate_tied(
    template: ProgramDecl,
    binders: tuple[str, ...],
    bindings: TemplateBindings,
    ties: SiteTies,
    drawn: dict[tuple[str, str], tuple[str, tuple[str, str]]],
    *,
    preserve_names: bool = False,
) -> tuple[ProgramStep, ...]:
    """Instantiate a draw, reading the sites it shares from earlier draws.

    A sample site that a ``share`` ties to another site is one site with
    it. When the caller has already drawn that site through a different
    program site, the draw is not repeated: the program reads the earlier
    value. Drawing one program twice still draws each of its sites twice,
    since a site shares only with the sites it is tied to.

    Parameters
    ----------
    template : ProgramDecl
        The program drawn from, under its flat-program name.
    binders : tuple[str, ...]
        The draw's pattern.
    bindings : TemplateBindings
        What the draw's arguments substitute for the program's parameters.
    ties : SiteTies
        The program's declared sharing.
    drawn : dict[tuple[str, str], tuple[str, tuple[str, str]]]
        The caller's draws so far: the site each draw is (its declaration
        and label after following ties) mapped to the caller's name for it
        and the program site that drew it. Updated in place.
    preserve_names : bool
        Keep body addresses for a standalone specialization.

    Returns
    -------
    tuple[ProgramStep, ...]
        The steps, as `instantiate_program` gives them.

    Raises
    ------
    TemplateError
        As `instantiate_program` raises.
    """
    keys = {name: ties.site(template.name, name) for name in sample_sites(template)}
    shared = shared_sites(template, ties, drawn)
    steps = instantiate_program(
        template, binders, bindings, preserve_names=preserve_names, shared=shared
    )
    rename, _ = template_renaming(
        template, binders, bindings, preserve_names=preserve_names, shared=shared
    )
    for name, key in keys.items():
        if name not in shared:
            drawn.setdefault(key, (rename[name], (template.name, name)))
    return steps


def _bound_names(steps: tuple[ProgramStep, ...]) -> list[str]:
    """Every name the steps bind, marginalization scopes included.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The steps.

    Returns
    -------
    list[str]
        The names in binding order, each once.
    """
    out: list[str] = []
    for step in steps:
        if isinstance(step, (SampleStep, ObserveStep)):
            out.extend(step.vars)
        elif isinstance(step, MarginalizeStep):
            out.append(step.var)
            out.extend(_bound_names(step.scope))
        elif isinstance(step, (LetStep, ScoreStep, CallStep)):
            out.append(step.name)
    seen: set[str] = set()
    unique: list[str] = []
    for name in out:
        if name not in seen:
            seen.add(name)
            unique.append(name)
    return unique


def written_statics(bindings: TemplateBindings) -> dict[str, QiecStaticArgument]:
    """What each static parameter of a program is written as in a type.

    Parameters
    ----------
    bindings : TemplateBindings
        What the draw's arguments substitute for the program's parameters.

    Returns
    -------
    dict[str, QiecStaticArgument]
        The argument of a size or type parameter, and the name of the
        declaration an object or morphism parameter takes.
    """
    return {
        name: QiecTypeName(name=target)
        for name, target in {**bindings.objects, **bindings.morphisms}.items()
    } | dict(bindings.statics)


def _object_names(bindings: TemplateBindings) -> dict[str, str]:
    """What each static parameter is written as in an object expression.

    Parameters
    ----------
    bindings : TemplateBindings
        What the draw's arguments substitute for the program's parameters.

    Returns
    -------
    dict[str, str]
        The declared object a parameter takes. A size that no object stands
        for is its number, which a constructor's dimension reads.
    """
    return {
        name: actual.name if isinstance(actual, QiecTypeName) else str(actual.value)
        for name, actual in bindings.statics.items()
        if isinstance(actual, QiecTypeName | QiecIndexLiteral)
    } | dict(bindings.objects)


def _rename_step(
    step: ProgramStep,
    bindings: TemplateBindings,
    rename: Mapping[str, str],
) -> ProgramStep:
    """One step under the substitution and the renaming.

    Parameters
    ----------
    step : ProgramStep
        The step.
    bindings : TemplateBindings
        What the draw's arguments substitute for the program's
        parameters.
    rename : Mapping[str, str]
        The caller's name of each name the program binds.

    Returns
    -------
    ProgramStep
        The rewritten step.

    Raises
    ------
    TemplateError
        If a scalar parameter is drawn through where only a number or
        a name fits.
    """
    objects = _object_names(bindings)
    values, morphisms = bindings.values, bindings.morphisms
    statics = written_statics(bindings)
    if isinstance(step, (SampleStep, ObserveStep)):
        variables: list[str] = []
        for name in step.vars:
            if isinstance(step, ObserveStep) and name in values:
                actual = values[name]
                if not isinstance(actual, LetExprVar):
                    raise TemplateError(
                        f"observed parameter {name!r} requires a named runtime value"
                    )
                variables.append(actual.name)
            else:
                variables.append(rename.get(name, name))
        renamed = step.with_(
            vars=tuple(variables),
            static_args=rename_template_statics(
                step.static_args, bindings.objects, bindings.morphisms, bindings.statics
            ),
            morphism=(
                step.morphism
                if step.morphism_is_module_bound
                else _rename_morphism(step.morphism, morphisms, rename)
            ),
            args=_rename_args(step.args, values, rename),
            index=None if step.index is None else _rename_object(step.index, objects),
            axes=_rename_axes(step.axes, objects),
            options=_rename_step_options(step.options, objects, values, rename),
        )
        if isinstance(renamed, SampleStep) and renamed.bindings:
            # A binding's label names an input of what the step runs; its
            # value is read in this program, so it is substituted.
            renamed = renamed.with_(
                bindings=_rename_bindings(renamed.bindings, objects, values, rename)
            )
        if isinstance(renamed, ObserveStep) and renamed.via is not None:
            renamed = renamed.with_(
                via=_rename_value_name(renamed.via, "via", values, rename),
                via_axes=None
                if renamed.via_axes is None
                else tuple(objects.get(name, name) for name in renamed.via_axes),
            )
        return renamed
    if isinstance(step, MarginalizeStep):
        return step.with_(
            static_args=rename_template_statics(
                step.static_args, bindings.objects, bindings.morphisms, bindings.statics
            ),
            var=rename.get(step.var, step.var),
            morphism=_rename_morphism(step.morphism, morphisms, rename),
            args=_rename_args(step.args, values, rename),
            index=None if step.index is None else _rename_object(step.index, objects),
            over=None if step.over is None else objects.get(step.over, step.over),
            over_objs=(
                None
                if step.over_objs is None
                else tuple(objects.get(name, name) for name in step.over_objs)
            ),
            options=_rename_step_options(step.options, objects, values, rename),
            scope=tuple(_rename_step(inner, bindings, rename) for inner in step.scope),
        )
    if isinstance(step, (LetStep, ScoreStep)):
        return step.with_(
            name=rename.get(step.name, step.name),
            value=_rename_expr(
                _rename_expr_statics(step.value, statics), objects, values, rename
            ),
        )
    if isinstance(step, CallStep):
        return step.with_(
            name=rename.get(step.name, step.name),
            call=step.call.with_(
                static_arguments=tuple(
                    rename_static_argument(argument, statics)
                    for argument in step.call.static_arguments
                ),
                arguments=tuple(
                    _rename_expr(
                        _rename_expr_statics(argument, statics),
                        objects,
                        values,
                        rename,
                    )
                    for argument in step.call.arguments
                ),
            ),
            bindings=_rename_bindings(step.bindings, objects, values, rename),
        )
    return step


def _rename_bindings(
    bindings: tuple[ApplyBinding, ...],
    objects: Mapping[str, str],
    values: Mapping[str, LetExprNode],
    rename: Mapping[str, str],
) -> tuple[ApplyBinding, ...]:
    """A step's bindings with their values under the substitution and renaming.

    Parameters
    ----------
    bindings : tuple[ApplyBinding, ...]
        The bindings.
    objects : Mapping[str, str]
        The object each object parameter takes.
    values : Mapping[str, LetExprNode]
        The expression each runtime parameter and input label takes.
    rename : Mapping[str, str]
        The caller's name of each name the program binds.

    Returns
    -------
    tuple[ApplyBinding, ...]
        The bindings, each label unchanged.
    """
    return tuple(
        binding.with_(value=_rename_expr(binding.value, objects, values, rename))
        for binding in bindings
    )


def _rename_step_options(
    options: tuple[OptionEntry, ...],
    objects: Mapping[str, str],
    values: Mapping[str, LetExprNode],
    rename: Mapping[str, str],
) -> tuple[OptionEntry, ...]:
    """Substitute static axes and runtime weights at their respective stages.

    Parameters
    ----------
    options : tuple[OptionEntry, ...]
        The draw's authored options.
    objects : Mapping[str, str]
        Actual static object names replacing formal axes.
    values : Mapping[str, LetExprNode]
        Actual runtime values replacing formal parameter names.
    rename : Mapping[str, str]
        Fresh names replacing locals of the instantiated body.

    Returns
    -------
    tuple[OptionEntry, ...]
        Options with static axes and weight dependencies substituted.

    Raises
    ------
    TemplateError
        If an actual weight expression has not been captured as a name or number.
    """
    result: list[OptionEntry] = []
    for entry in options:
        option = entry.value
        if entry.key in {"over", "iid_over"}:
            option = _rename_axis_option(option, objects)
            entry = entry.with_(value=option)
        from quivers._observation import EVENT_OPTIONS

        if entry.key == "via" and isinstance(option, OptionName):
            option = option.with_(
                value=_rename_value_name(option.value, "via", values, rename)
            )
            entry = entry.with_(value=option)
        if entry.key in {"weights", *EVENT_OPTIONS} and isinstance(option, OptionName):
            actual = values.get(option.value)
            if actual is None:
                option = option.with_(value=rename.get(option.value, option.value))
            elif isinstance(actual, LetExprVar):
                option = option.with_(value=actual.name)
            elif isinstance(actual, LetExprLiteral):
                option = OptionNumber(value=actual.value)
            else:
                raise TemplateError(
                    f"observation {entry.key} requires a named value or number"
                )
            entry = entry.with_(value=option)
        result.append(entry)
    return tuple(result)


def _rename_axis_option(option: OptionValue, objects: Mapping[str, str]) -> OptionValue:
    """An axis option with the objects it names replaced.

    Parameters
    ----------
    option : OptionValue
        The option's value: an axis, or a list of them.
    objects : Mapping[str, str]
        The object each object parameter takes.

    Returns
    -------
    OptionValue
        The option over the objects taken.
    """
    if isinstance(option, OptionName | OptionString):
        return option.with_(value=objects.get(option.value, option.value))
    if isinstance(option, OptionList):
        return option.with_(
            items=tuple(_rename_axis_option(item, objects) for item in option.items)
        )
    return option


def _rename_value_name(
    name: str,
    option: str,
    values: Mapping[str, LetExprNode],
    rename: Mapping[str, str],
) -> str:
    """Rename a runtime name an option of a step refers to.

    Parameters
    ----------
    name : str
        The name the option refers to.
    option : str
        The option, named in errors.
    values : Mapping[str, LetExprNode]
        Actual runtime values replacing formal parameter names.
    rename : Mapping[str, str]
        Fresh names replacing locals of the instantiated body.

    Returns
    -------
    str
        The name in the caller's program.

    Raises
    ------
    TemplateError
        If the actual value of a formal parameter is not a name.
    """
    actual = values.get(name)
    if actual is None:
        return rename.get(name, name)
    if isinstance(actual, LetExprVar):
        return actual.name
    raise TemplateError(f"observation {option} requires a named runtime value")


def _rename_morphism(
    name: str, morphisms: Mapping[str, str], rename: Mapping[str, str]
) -> str:
    """The morphism a step draws through, under the substitutions.

    Parameters
    ----------
    name : str
        The name the step names.
    morphisms : Mapping[str, str]
        The declared morphism each morphism parameter takes.
    rename : Mapping[str, str]
        The caller's name of each name the program binds.

    Returns
    -------
    str
        The morphism the parameter takes, the renamed local a
        let-bound morphism was renamed to, or the name itself.
    """
    replacement = morphisms.get(name)
    if replacement is not None:
        return replacement
    return rename.get(name, name)


def _rename_args(
    args: tuple[DrawArg, ...] | None,
    values: Mapping[str, LetExprNode],
    rename: Mapping[str, str],
) -> tuple[DrawArg, ...] | None:
    """Draw arguments under the substitution and the renaming.

    Parameters
    ----------
    args : tuple[DrawArg, ...] | None
        The arguments.
    values : Mapping[str, LetExprNode]
        The expression each scalar parameter takes.
    rename : Mapping[str, str]
        The caller's name of each name the program binds.

    Returns
    -------
    tuple[DrawArg, ...] | None
        The rewritten arguments.

    Raises
    ------
    TemplateError
        If a scalar parameter used as a draw argument takes an
        expression that is neither a number nor a name.
    """
    if args is None:
        return None
    replaced = {
        **{old: LetExprVar(name=new) for old, new in rename.items()},
        **values,
    }
    out: list[DrawArg] = []
    for argument in args:
        if isinstance(argument, DrawArgNamed):
            rewritten = _rename_args((argument.value,), values, rename)
            assert rewritten is not None
            out.append(argument.with_(value=rewritten[0]))
        elif isinstance(argument, DrawArgDist):
            out.append(
                argument.with_(args=_rename_args(argument.args, values, rename) or ())
            )
        elif isinstance(argument, DrawArgList):
            out.append(
                argument.with_(items=_rename_args(argument.items, values, rename) or ())
            )
        elif isinstance(argument, DrawArgName):
            replacement = values.get(argument.text)
            if replacement is not None:
                out.append(_draw_argument(replacement, argument))
            else:
                out.append(
                    argument.with_(text=rename.get(argument.text, argument.text))
                )
        elif isinstance(argument, DrawArgValue):
            out.append(
                argument.with_(value=substitute_let_expr(argument.value, replaced))
            )
        elif isinstance(argument, DrawArgIndex):
            out.append(
                argument.with_(
                    name=_argument_name(argument.name, values, rename),
                    indices=tuple(
                        substitute_let_expr(index, replaced)
                        for index in argument.indices
                    ),
                )
            )
        else:
            out.append(argument)
    return tuple(out)


def _argument_name(
    name: str,
    values: Mapping[str, LetExprNode],
    rename: Mapping[str, str],
) -> str:
    """The name of an indexed argument's tensor after substitution.

    Parameters
    ----------
    name : str
        The name written.
    values : Mapping[str, LetExprNode]
        The expression each parameter takes.
    rename : Mapping[str, str]
        The new name of each binder.

    Returns
    -------
    str
        The name.

    Raises
    ------
    TemplateError
        If the parameter takes an expression that is no name.
    """
    replacement = values.get(name)
    if replacement is None:
        return rename.get(name, name)
    if isinstance(replacement, LetExprVar):
        return replacement.name
    raise TemplateError(f"indexed parameter {name!r} requires a named value")


def _draw_argument(value: LetExprNode, argument: DrawArgName) -> DrawArg:
    """A scalar parameter's expression as a draw argument.

    Parameters
    ----------
    value : LetExprNode
        The expression the parameter takes.
    argument : DrawArgName
        The argument naming the parameter, for its position.

    Returns
    -------
    DrawArg
        A number or a name.

    Raises
    ------
    TemplateError
        If the expression is neither.
    """
    if isinstance(value, LetExprLiteral):
        return DrawArgScalar(value=value.value, line=argument.line, col=argument.col)
    if isinstance(value, LetExprVar):
        return DrawArgName(text=value.name, line=argument.line, col=argument.col)
    raise TemplateError(
        f"parameter {argument.text!r} is drawn through, so it takes a number or a name"
    )


def instantiate_header(
    expression: ObjectExpr, statics: Mapping[str, QiecStaticArgument]
) -> ObjectExpr:
    """A domain or codomain whose applied types are at a draw's arguments.

    Parameters
    ----------
    expression : ObjectExpr
        The domain or codomain as the program writes it.
    statics : Mapping[str, QiecStaticArgument]
        The argument each static parameter takes (`written_statics`).

    Returns
    -------
    ObjectExpr
        The expression, each `ObjectOfType` over the arguments.

    Raises
    ------
    StaticIndexError
        If a parameter in an index position takes an argument that is no
        size, or one in a type position takes a size.
    """
    if isinstance(expression, ObjectProduct | ObjectCoproduct):
        return expression.with_(
            components=tuple(
                instantiate_header(item, statics) for item in expression.components
            )
        )
    if not isinstance(expression, ObjectOfType):
        return expression
    replaced = rename_static_argument(expression.type_expr, statics)
    assert isinstance(replaced, QiecTypeExpr)
    return expression.with_(type_expr=replaced)


def _substitute_type_names(
    type_expr: QiecTypeExpr, substitutions: Mapping[str, ObjectExpr]
) -> QiecTypeExpr:
    """Substitute static objects in a type a program's header applies.

    Parameters
    ----------
    type_expr : QiecTypeExpr
        The type.
    substitutions : Mapping[str, ObjectExpr]
        The object each parameter takes.

    Returns
    -------
    QiecTypeExpr
        The type, each parameter replaced by the name, size, or type its
        object writes.

    Raises
    ------
    TemplateError
        If a parameter the type names takes an object expression that is no
        name, size, or applied type.
    """
    names: dict[str, QiecStaticArgument] = {}
    for name, actual in substitutions.items():
        if isinstance(actual, TypeName):
            names[name] = (
                QiecIndexLiteral(value=int(actual.name))
                if actual.name.isdigit()
                else QiecTypeName(name=actual.name)
            )
        elif isinstance(actual, ObjectOfType):
            names[name] = actual.type_expr
        elif isinstance(actual, DiscreteConstructor) and len(actual.args) == 1:
            size = actual.args[0]
            names[name] = (
                QiecIndexLiteral(value=int(size))
                if size.isdigit()
                else QiecTypeName(name=size)
            )
    for name in substitutions.keys() - names.keys():
        if rename_static_argument(type_expr, {name: QiecTypeName(name="")}) == (
            type_expr
        ):
            continue
        raise TemplateError(
            f"object parameter {name!r} is an argument of a type in the "
            "program's header, so it takes a named object or a size"
        )
    replaced = rename_static_argument(type_expr, names)
    assert isinstance(replaced, QiecTypeExpr)
    return replaced


def names_static_parameter(expression: ObjectExpr, program: ProgramDecl) -> bool:
    """Whether a header's object expression applies a type at a static parameter.

    Parameters
    ----------
    expression : ObjectExpr
        A factor of the program's domain or codomain.
    program : ProgramDecl
        The program.

    Returns
    -------
    bool
        True for ``Weights[R, 3]`` in a program with the parameter ``R``.
    """
    names = {
        binder.name
        for binder in program.binders
        if isinstance(binder, QiecTypeBinder | QiecIndexBinder | QiecEffectBinder)
    } | {parameter.name for parameter in program.type_params or ()}
    marker = {name: QiecTypeName(name="") for name in names}
    return instantiate_header(expression, marker) != expression


def substitute_program_object(
    expression: ObjectExpr, substitutions: Mapping[str, ObjectExpr]
) -> ObjectExpr:
    """Substitute static objects throughout categorical type syntax.

    Substitution is simultaneous: actual expressions are inserted unchanged
    except for the reference's source span. Constructor dimensions and effect
    names require a named actual; object operators accept arbitrary expressions.
    """
    if not substitutions:
        return expression
    if isinstance(expression, TypeName):
        replacement = substitutions.get(expression.name)
        return (
            expression
            if replacement is None
            else replacement.with_(line=expression.line, col=expression.col)
        )
    if isinstance(expression, ObjectOfType):
        return expression.with_(
            type_expr=_substitute_type_names(expression.type_expr, substitutions)
        )
    if isinstance(expression, ObjectProduct | ObjectCoproduct):
        return expression.with_(
            components=tuple(
                substitute_program_object(item, substitutions)
                for item in expression.components
            )
        )
    if isinstance(expression, ObjectSlash):
        return expression.with_(
            result=substitute_program_object(expression.result, substitutions),
            argument=substitute_program_object(expression.argument, substitutions),
        )

    def name_actual(name: str) -> str:
        replacement = substitutions.get(name)
        if replacement is None:
            return name
        if not isinstance(replacement, TypeName):
            raise TemplateError(
                f"static constructor dimension or effect {name!r} requires a named object or literal"
            )
        return replacement.name

    if isinstance(expression, ObjectEffectApply):
        return expression.with_(
            effect=name_actual(expression.effect),
            args=tuple(
                substitute_program_object(item, substitutions)
                for item in expression.args
            ),
        )
    if isinstance(expression, DiscreteConstructor | ContinuousConstructor):

        def option_actual(value: float | int | str) -> float | int | str:
            if not isinstance(value, str) or value not in substitutions:
                return value
            rewritten = name_actual(value)
            try:
                return int(rewritten)
            except ValueError:
                return rewritten

        return expression.with_(
            args=tuple(name_actual(item) for item in expression.args),
            kwargs={
                key: option_actual(value) for key, value in expression.kwargs.items()
            },
        )
    raise TypeError(f"object substitution does not cover {type(expression).__name__}")


def _rename_object(expr: ObjectExpr, objects: Mapping[str, str]) -> ObjectExpr:
    """Substitute named objects while preserving authored source spans."""
    return substitute_program_object(
        expr, {name: TypeName(name=actual) for name, actual in objects.items()}
    )


def _rename_axes(axes: AxisSpec | None, objects: Mapping[str, str]) -> AxisSpec | None:
    """An axis annotation under the object substitution.

    Parameters
    ----------
    axes : AxisSpec | None
        The annotation.
    objects : Mapping[str, str]
        The object each object parameter takes.

    Returns
    -------
    AxisSpec | None
        The rewritten annotation.
    """
    if axes is None:
        return None
    return axes.with_(
        over=tuple(objects.get(name, name) for name in axes.over),
        iid_over=tuple(objects.get(name, name) for name in axes.iid_over),
    )


def _rename_expr_statics(
    expr: LetExprNode, statics: Mapping[str, QiecStaticArgument]
) -> LetExprNode:
    """A template's let expression with its static parameters replaced.

    The types an expression writes, such as the axis of ``for r : Fin R. e``
    and the type of ``(e : Weights[R])``, may name the template's static
    parameters. They are replaced before the caller's expressions enter, so
    a name of the caller's is never read as a parameter.

    Parameters
    ----------
    expr : LetExprNode
        The expression as the template writes it.
    statics : Mapping[str, QiecStaticArgument]
        The argument each static parameter takes.

    Returns
    -------
    LetExprNode
        The expression over the arguments.

    Raises
    ------
    StaticIndexError
        If a parameter in an index position takes an argument that is no
        size, or one in a type position takes a size.
    """
    if not statics:
        return expr

    def replace_type(type_expr: QiecTypeExpr) -> QiecTypeExpr:
        """The type over the arguments.

        Parameters
        ----------
        type_expr : QiecTypeExpr
            The type.

        Returns
        -------
        QiecTypeExpr
            The type.
        """
        replaced = rename_static_argument(type_expr, statics)
        if isinstance(replaced, QiecTypeExpr):
            return replaced
        raise StaticIndexError(
            f"line {type_expr.line}, col {type_expr.col}: a size is substituted "
            "where a type is expected"
        )

    def replace(node: LetExprNode) -> LetExprNode:
        """The node with the types it writes itself over the arguments.

        Parameters
        ----------
        node : LetExprNode
            The node.

        Returns
        -------
        LetExprNode
            The node.
        """
        if isinstance(node, LetExprTabulation | LetExprReduction):
            return node.with_(
                binders=tuple(
                    binder.with_(axis=replace_type(binder.axis))
                    for binder in node.binders
                )
            )
        if isinstance(node, QiecAnnotatedValue):
            return node.with_(type_expr=replace_type(node.type_expr))
        if isinstance(node, QiecConstructorValue):
            return node.with_(
                static_arguments=tuple(
                    rename_static_argument(argument, statics)
                    for argument in node.static_arguments
                )
            )
        return node

    return map_let_expr(expr, replace)


def _rename_expr(
    expr: LetExprNode,
    objects: Mapping[str, str],
    values: Mapping[str, LetExprNode],
    rename: Mapping[str, str],
) -> LetExprNode:
    """A let expression under the substitution and the renaming.

    One capture-avoiding substitution over the whole expression: a
    scalar parameter becomes the expression it takes and a name the
    program binds becomes the caller's name wherever it occurs free; a
    lambda parameter or factor binder shadows a name of the same
    spelling and is renamed if it would capture a substituted name. An
    object parameter in a factor binder's index becomes the object it
    takes.

    Parameters
    ----------
    expr : LetExprNode
        The expression.
    objects : Mapping[str, str]
        The object each object parameter takes.
    values : Mapping[str, LetExprNode]
        The expression each scalar parameter takes.
    rename : Mapping[str, str]
        The caller's name of each name the program binds.

    Returns
    -------
    LetExprNode
        The rewritten expression.

    Raises
    ------
    TypeError
        If the expression contains a let-expression variant the
        substitution does not cover.
    """
    substitution: dict[str, LetExprNode] = {
        name: LetExprVar(name=target) for name, target in rename.items()
    }
    substitution.update(values)

    def substitute_objects(node: LetExprNode) -> LetExprNode:
        """Rename the objects a factor's binders range over.

        Parameters
        ----------
        node : LetExprNode
            The expression.

        Returns
        -------
        LetExprNode
            The expression, its factor binders' objects renamed.
        """
        if not isinstance(node, LetExprFactor):
            return node
        return node.with_(
            binders=tuple(
                binder.with_(index=_rename_object(binder.index, objects))
                for binder in node.binders
            )
        )

    return map_let_expr(substitute_let_expr(expr, substitution), substitute_objects)


__all__ = ["INLINED_SEPARATOR"]
