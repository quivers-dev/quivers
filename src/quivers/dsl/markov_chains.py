"""Scan cells whose state is a marginalized latent, summed out by a message algebra.

A program ``cell(x_t, z_prev) : X * S -> S`` whose body binds lets, then
marginalizes a latent ``z : S`` drawn from a transition family that reads
``z_prev``, observes what ``z`` emits inside the block, and returns ``z``,
is a step of a Markov chain. Returning the marginalized latent carries it to
the next position, so its sum (or integral) extends over the rest of the
chain: ``scan(cell, init=...)`` denotes the chain with every state summed
out.

How the states are summed out is the transition family's declared
[message algebra][quivers.qiec.chain_messages.ChainMessages]: the forward
algorithm in ``O(T K^2)`` for a family declaring finite messages over a
finite state of ``K`` values, and the Kalman filter for a family declaring
Gaussian messages over a real state, when the transition's location is
affine in the previous state and every observation of the block is
linear-Gaussian in the state.

This module recognizes such a cell from its syntax and refuses the forms
no declared algebra covers, for every consumer of the expanded module: the
compiler, the checked elaboration, and the transpilers.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, NoReturn

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    DefineDecl,
    DrawArg,
    DrawArgIndex,
    DrawArgName,
    DrawArgNamed,
    DrawArgScalar,
    LetExprIndex,
    LetExprLiteral,
    LetExprNode,
    LetExprVar,
    MorphismDecl,
    OptionName,
    OptionNumber,
    Expr,
    ExprScan,
    LetStep,
    Module,
    MarginalizeStep,
    ObjectExpr,
    ObjectProduct,
    ObserveStep,
    ProgramDecl,
    ProgramStep,
    ScoreStep,
    TypeName,
)
from quivers.dsl.affine_reads import affinity, reads_any
from quivers.dsl.latent_weights import network_kind
from quivers.dsl.step_resolution import (
    SourceLocated,
    located,
    StepResolutionError,
    _expr_ident_names,
)
from quivers.qiec.chain_messages import ChainMessages, FiniteMessages, GaussianMessages
from quivers.qiec.families import DistributionFamily
from quivers.qiec.names import member_name


class MarkovCell(dx.Model):
    """A scan cell that marginalizes and returns its next state.

    Parameters
    ----------
    name : str
        The cell program's name.
    entry : str
        The parameter holding one position's entry.
    previous : str
        The parameter holding the previous state.
    latent : str
        The marginalized next state, which the cell returns.
    entry_object : ObjectExpr
        The object of one position's entry, the domain's first factor.
    state_object : ObjectExpr
        The object of the state, the cell's codomain.
    prefix : tuple[LetStep, ...]
        The lets before the block, which may read the entry and the
        previous state.
    block : MarginalizeStep
        The block marginalizing the next state.
    """

    name: str
    entry: str
    previous: str
    latent: str
    entry_object: ObjectExpr
    state_object: ObjectExpr
    prefix: tuple[LetStep, ...]
    block: MarginalizeStep


def returns_marginalized_latent(declaration: ProgramDecl) -> bool:
    """Whether a program returns the latent a top-level block marginalizes.

    Such a program has no value on its own, since the latent it returns
    is summed out; it is a step of a marginalized chain and runs only as
    the cell of a scan.

    Parameters
    ----------
    declaration : ProgramDecl
        The program.

    Returns
    -------
    bool
        ``True`` when the program returns one name and a ``marginalize``
        block among its top-level steps binds it.
    """
    if len(declaration.return_vars) != 1:
        return False
    returned = declaration.return_vars[0]
    return any(
        isinstance(step, MarginalizeStep) and step.var == returned
        for step in declaration.draws
    )


def chain_cells(module: Module) -> frozenset[str]:
    """The programs a module scans as the cells of marginalized chains.

    Parameters
    ----------
    module : Module
        The parsed module.

    Returns
    -------
    frozenset[str]
        Every program that returns the latent it marginalizes and is the
        cell of a ``scan`` in some ``define``. Such a program has no value
        of its own and is compiled only as the chain that scans it; any
        other program, one that returns a marginalized latent included,
        compiles as written.
    """
    programs = {
        statement.name: statement
        for statement in module.statements
        if isinstance(statement, ProgramDecl)
    }
    scanned: set[str] = set()
    for statement in module.statements:
        if isinstance(statement, DefineDecl):
            scanned |= _scanned_names(statement.expr)
    return frozenset(
        name
        for name in scanned
        if name in programs and returns_marginalized_latent(programs[name])
    )


def _scanned_names(expr: Expr) -> set[str]:
    """The names a ``scan`` inside an expression runs as its cell.

    Parameters
    ----------
    expr : Expr
        A ``define``'s right-hand side.

    Returns
    -------
    set[str]
        The names under every ``scan(...)`` in the expression.
    """
    if isinstance(expr, ExprScan):
        return set(_expr_ident_names(expr.expr))
    found: set[str] = set()
    for field in ("left", "right", "inner", "expr", "phi"):
        child = getattr(expr, field, None)
        if isinstance(child, Expr):
            found |= _scanned_names(child)
    for child in getattr(expr, "exprs", ()) or ():
        if isinstance(child, Expr):
            found |= _scanned_names(child)
    return found


def markov_cell(declaration: ProgramDecl) -> MarkovCell:
    """Read a cell that marginalizes and returns its next state.

    Parameters
    ----------
    declaration : ProgramDecl
        A program for which
        `returns_marginalized_latent`
        holds.

    Returns
    -------
    MarkovCell
        The cell's parts.

    Raises
    ------
    StepResolutionError
        If the program is not of the form a message algebra sums out:
        two parameters over ``X * S`` returning ``S``; lets before the
        block and nothing after it; a block over ``S``, ungrouped,
        reduced by log-sum-exp (the default), holding only lets,
        observations of one value per position, and scores. The transition family
        and what its algebra needs are checked by
        `chain_messages`.
    """
    name = declaration.name
    factors = (
        declaration.domain.components
        if isinstance(declaration.domain, ObjectProduct)
        else (declaration.domain,)
    )
    if declaration.params is None or len(declaration.params) != 2 or len(factors) != 2:
        _refuse(
            "state",
            name,
            f"the cell {name!r} of a marginalized chain takes an entry and the "
            f"previous state, `program {name}(x_t, z_prev) : X * S -> S`",
            declaration,
        )
    if not _same_object(factors[1], declaration.codomain):
        _refuse(
            "state",
            name,
            f"the cell {name!r} returns a state of another object than the "
            f"previous state it reads; its type is `X * S -> S`",
            declaration,
        )
    latent = declaration.return_vars[0]
    index = next(
        position
        for position, step in enumerate(declaration.draws)
        if isinstance(step, MarginalizeStep) and step.var == latent
    )
    block = declaration.draws[index]
    assert isinstance(block, MarginalizeStep)
    prefix: list[LetStep] = []
    for step in declaration.draws[:index]:
        if not isinstance(step, LetStep):
            _refuse(
                "step",
                name,
                f"the cell {name!r} of a marginalized chain binds only lets "
                f"before the block over {latent!r}; {_describe(step)} at line "
                f"{_line(step)} has no place in a marginalized chain",
                located(step),
            )
        prefix.append(step)
    if declaration.draws[index + 1 :]:
        _refuse(
            "step",
            name,
            f"the cell {name!r} of a marginalized chain ends with the block over "
            f"{latent!r}; {_describe(declaration.draws[index + 1])} at line "
            f"{_line(declaration.draws[index + 1])} follows it",
            located(declaration.draws[index + 1]),
        )
    if block.over is not None or block.over_objs:
        _refuse(
            "grouped",
            name,
            f"the block over {latent!r} in the cell {name!r} is grouped; a "
            f"marginalized chain sums one state per position",
            block,
        )
    if block.index is not None and not _same_object(block.index, declaration.codomain):
        _refuse(
            "state",
            name,
            f"the block over {latent!r} in the cell {name!r} ranges over another "
            f"object than the state the cell returns",
            block,
        )
    if block.reduction not in (None, "logsumexp"):
        _refuse(
            "reduction",
            name,
            f"the block over {latent!r} in the cell {name!r} reduces by "
            f"{block.reduction!r}; a marginalized chain sums its states, "
            f"`reduction=logsumexp`",
            block,
        )
    for step in block.scope:
        if not isinstance(step, LetStep | ObserveStep | ScoreStep):
            _refuse(
                "step",
                name,
                f"the block over {latent!r} in the cell {name!r} holds lets, "
                f"observations, and scores; {_describe(step)} at line "
                f"{_line(step)} has no place in a marginalized chain",
                located(step),
            )
        if isinstance(step, ObserveStep) and (
            len(step.vars) != 1
            or step.index is not None
            or step.axes is not None
            or step.via is not None
        ):
            _refuse(
                "observation",
                name,
                f"the cell {name!r} observes one value per position; the "
                f"observation at line {step.line} is plated, grouped, or "
                f"destructured",
                step,
            )
    entry, previous = declaration.params
    return MarkovCell(
        name=name,
        entry=entry,
        previous=previous,
        latent=latent,
        entry_object=factors[0],
        state_object=declaration.codomain,
        prefix=tuple(prefix),
        block=block,
    )


def chain_row_program(program: str, step: str) -> str:
    """The name of the program a marginalized chain's cell elaborates to.

    The checked module holds, for each marginalized chain, the program
    that evaluates the cell at one entry and one previous state (the
    row of the chain's weights); the compiled runtime reads the checked
    types of the cell's bindings from it.

    Parameters
    ----------
    program : str
        The scanning program.
    step : str
        The name the scanning program binds the chain to.

    Returns
    -------
    str
        The row program's name, a member of the scanning program.
    """
    return member_name(program, f"{step}_chain_row")


type ChainStart = Literal["given", "zero", "learned"]
"""How a chain's ``init=`` is given: an input label the apply step binds,
absent (the zero state), or a learned initial state."""


class GaussianTerm(dx.Model):
    """The location and spread of a draw from a Gaussian family.

    Parameters
    ----------
    location : LetExprNode
        The location argument as an expression.
    spread : LetExprNode
        The spread argument as an expression.
    form : SpreadForm
        How the spread determines the covariance.
    """

    location: LetExprNode
    spread: LetExprNode
    form: Literal["covariance", "precision", "scale_tril", "scale"]


class GaussianObservation(dx.Model):
    """One linear-Gaussian observation of a Gaussian chain's block.

    Parameters
    ----------
    response : str
        The observed name.
    term : GaussianTerm
        Its location (affine in the state) and spread.
    weight : LetExprNode | None
        Its ``weights=`` option as an expression, or ``None``.
    """

    response: str
    term: GaussianTerm
    weight: LetExprNode | None = None


class GaussianChain(dx.Model):
    """What the Kalman filter of a chain reads from its cell.

    Parameters
    ----------
    transition : GaussianTerm
        The transition: its location affine in the previous state.
    observations : tuple[GaussianObservation, ...]
        The block's observations, in source order.
    """

    transition: GaussianTerm
    observations: tuple[GaussianObservation, ...]


def affine_functions(module: Module) -> frozenset[str]:
    """The learned functions a module declares that are affine maps.

    A ``[role=function]`` morphism whose network is linear (no hidden
    layer) or the identity, with the identity output, computes
    ``W x + b``.

    Parameters
    ----------
    module : Module
        The module.

    Returns
    -------
    frozenset[str]
        The names of those functions.
    """
    found: set[str] = set()
    for statement in module.statements:
        if not isinstance(statement, MorphismDecl):
            continue
        options = {entry.key: entry.value for entry in statement.options}
        role = options.get("role")
        output = options.get("output")
        if not (isinstance(role, OptionName) and str(role.value) == "function"):
            continue
        if output is not None and not (
            isinstance(output, OptionName) and str(output.value) == "identity"
        ):
            continue
        if network_kind(statement) in ("linear", "identity"):
            found.update(statement.names)
    return frozenset(found)


def chain_messages(
    cell: MarkovCell,
    families: Mapping[str, DistributionFamily],
    start: ChainStart,
    affine: frozenset[str] = frozenset(),
) -> ChainMessages:
    """The message algebra that sums a chain's states out, checked.

    Parameters
    ----------
    cell : MarkovCell
        The chain's cell.
    families : Mapping[str, DistributionFamily]
        The families in scope, by name.
    start : ChainStart
        How the scan gives its ``init=``.
    affine : frozenset[str]
        The learned functions that are affine maps.

    Returns
    -------
    ChainMessages
        The transition family's declared algebra.

    Raises
    ------
    StepResolutionError
        ``scan:marginal:family:<cell>`` when the transition family
        declares no message algebra, ``scan:marginal:init:<cell>`` when
        a finite chain names no distribution of its first state, and the
        refusals of `gaussian_chain` for a Gaussian chain.
    """
    family = families.get(cell.block.morphism)
    messages = None if family is None else family.chain_messages
    if messages is None:
        _refuse(
            "family",
            cell.name,
            f"the cell {cell.name!r} draws its next state {cell.latent!r} from "
            f"{cell.block.morphism!r}, which declares no message algebra for "
            f"marginalized chains; the transition family of a marginalized "
            f"chain declares one (finite messages, summed by the forward "
            f"algorithm, or Gaussian messages, summed by the Kalman filter)",
            cell.block,
        )
    if isinstance(messages, FiniteMessages) and start != "given":
        _refuse(
            "init",
            cell.name,
            f"the marginalized chain over {cell.name!r} names no distribution of "
            f"its first state; finite messages start from one, so write "
            f"`scan({cell.name}, init=p)` with `p` a probability vector over the "
            f"states bound before the scan",
            cell.block,
        )
    if isinstance(messages, GaussianMessages):
        gaussian_chain(cell, families, affine)
    return messages


def gaussian_chain(
    cell: MarkovCell,
    families: Mapping[str, DistributionFamily],
    affine: frozenset[str] = frozenset(),
) -> GaussianChain:
    """Read a chain the Kalman filter sums out, checking linearity.

    Parameters
    ----------
    cell : MarkovCell
        A chain whose transition family declares Gaussian messages.
    families : Mapping[str, DistributionFamily]
        The families in scope, by name.
    affine : frozenset[str]
        The learned functions that are affine maps.

    Returns
    -------
    GaussianChain
        The transition and observations as expressions.

    Raises
    ------
    StepResolutionError
        ``scan:marginal:parameters:<cell>`` when a draw does not give its
        location and exactly one spread; ``scan:marginal:family:<cell>``
        when an observation's family declares no Gaussian messages;
        ``scan:marginal:affine:<cell>`` when the transition's location is
        not affine in the previous state, an observation's location is
        not affine in the state or reads the previous state, or a spread
        or weight reads a state; ``scan:marginal:score:<cell>`` when the
        block holds a score.
    """
    lets: dict[str, LetExprNode] = {let.name: let.value for let in cell.prefix}
    for step in cell.block.scope:
        if isinstance(step, ScoreStep):
            # A factor that reads a state takes the message out of the
            # Gaussian family; one that reads none weighs its position
            # alone, independently of the states the chain sums.
            _refuse(
                "score",
                cell.name,
                f"the score {step.name!r} at line {step.line} has no place in a "
                f"chain with Gaussian messages: a score that reads a state "
                f"multiplies the message by a factor that is not Gaussian, so the "
                f"Kalman filter has no closed form for it, and a score that reads "
                f"no state weighs its position alone, which the scanning program "
                f"scores outside the chain",
                step,
            )
        if isinstance(step, LetStep):
            lets[step.name] = step.value
    family = families[cell.block.morphism]
    transition = _gaussian_term(
        cell,
        family,
        cell.block.args,
        f"the transition of {cell.latent!r}",
        cell.block,
    )
    previous = frozenset({cell.previous})
    reading = affinity(transition.location, previous, lets, lambda name: name in affine)
    if reading.obstacle is not None:
        _refuse(
            "affine",
            cell.name,
            f"Gaussian messages need the location of the transition of "
            f"{cell.latent!r} affine in the previous state {cell.previous!r}; "
            f"{reading.obstacle.describe()} is not",
            cell.block,
        )
    states = frozenset({cell.previous, cell.latent})
    if reads_any(transition.spread, states, lets):
        _refuse(
            "affine",
            cell.name,
            f"Gaussian messages need the spread of the transition of "
            f"{cell.latent!r} to read no state; it reads {cell.previous!r}",
            cell.block,
        )
    observations: list[GaussianObservation] = []
    for step in cell.block.scope:
        if not isinstance(step, ObserveStep):
            continue
        response = step.vars[0]
        observed = families.get(step.morphism)
        if observed is None or not isinstance(
            observed.chain_messages, GaussianMessages
        ):
            _refuse(
                "family",
                cell.name,
                f"the observation of {response!r} at line {step.line} draws from "
                f"{step.morphism!r}, which declares no Gaussian messages; every "
                f"observation of a chain with Gaussian messages is from a family "
                f"declaring them, so that conditioning keeps the message Gaussian",
                step,
            )
        term = _gaussian_term(
            cell, observed, step.args, f"the observation of {response!r}", step
        )
        reading = affinity(
            term.location,
            frozenset({cell.latent}),
            lets,
            lambda name: name in affine,
        )
        if reading.obstacle is not None:
            _refuse(
                "affine",
                cell.name,
                f"Gaussian messages need the location of the observation of "
                f"{response!r} affine in the state {cell.latent!r}; "
                f"{reading.obstacle.describe()} is not",
                step,
            )
        if reads_any(term.location, previous, lets):
            _refuse(
                "affine",
                cell.name,
                f"Gaussian messages need the observation of {response!r} to read "
                f"the state {cell.latent!r} alone; its location reads the previous "
                f"state {cell.previous!r}",
                step,
            )
        if reads_any(term.spread, states, lets):
            _refuse(
                "affine",
                cell.name,
                f"Gaussian messages need the spread of the observation of "
                f"{response!r} to read no state",
                step,
            )
        weight = _weight_expression(step)
        if weight is not None and reads_any(weight, states, lets):
            _refuse(
                "affine",
                cell.name,
                f"Gaussian messages need the weight of the observation of "
                f"{response!r} to read no state",
                step,
            )
        observations.append(
            GaussianObservation(response=response, term=term, weight=weight)
        )
    return GaussianChain(transition=transition, observations=tuple(observations))


def _gaussian_term(
    cell: MarkovCell,
    family: DistributionFamily,
    arguments: tuple[DrawArg, ...] | None,
    what: str,
    at: SourceLocated,
) -> GaussianTerm:
    """The location and spread a Gaussian draw gives.

    Parameters
    ----------
    cell : MarkovCell
        The chain's cell, for diagnostics.
    family : DistributionFamily
        The draw's family, which declares Gaussian messages.
    arguments : tuple[DrawArg, ...] | None
        The draw's arguments.
    what : str
        The draw, as a diagnostic names it.
    at : SourceLocated
        The draw's step, which a refusal is located at.

    Returns
    -------
    GaussianTerm
        The location and spread as expressions.

    Raises
    ------
    StepResolutionError
        ``scan:marginal:parameters:<cell>`` unless the arguments give the
        location and exactly one declared spread, each a name, an indexed
        name, or a number.
    """
    messages = family.chain_messages
    assert isinstance(messages, GaussianMessages)
    named: dict[str, DrawArg] = {}
    for position, argument in enumerate(arguments or ()):
        if isinstance(argument, DrawArgNamed):
            named[argument.parameter] = argument.value
        elif position < len(family.parameters):
            named[family.parameters[position].name] = argument
    spreads = [
        (spread, named[spread.parameter])
        for spread in messages.spreads
        if spread.parameter in named
    ]
    location = named.get(messages.location)
    expected = ", ".join(spread.parameter for spread in messages.spreads)
    if location is None or len(spreads) != 1 or len(named) != 2:
        _refuse(
            "parameters",
            cell.name,
            f"{what} in the cell {cell.name!r} gives {messages.location}= and "
            f"exactly one of {expected}, and nothing else",
            at,
        )
    spread, value = spreads[0]
    return GaussianTerm(
        location=_draw_expression(cell, location, what),
        spread=_draw_expression(cell, value, what),
        form=spread.form,
    )


def _draw_expression(cell: MarkovCell, argument: DrawArg, what: str) -> LetExprNode:
    """A draw argument as the let expression it denotes.

    Parameters
    ----------
    cell : MarkovCell
        The chain's cell, for diagnostics.
    argument : DrawArg
        A name, an indexed name, or a number.
    what : str
        The draw, as a diagnostic names it.

    Returns
    -------
    LetExprNode
        The expression.

    Raises
    ------
    StepResolutionError
        ``scan:marginal:parameters:<cell>`` for a nested family or a list.
    """
    if isinstance(argument, DrawArgName):
        return LetExprVar(name=argument.text, line=argument.line, col=argument.col)
    if isinstance(argument, DrawArgIndex):
        return LetExprIndex(
            array=LetExprVar(name=argument.name, line=argument.line, col=argument.col),
            indices=tuple(
                LetExprVar(name=index, line=argument.line, col=argument.col)
                for index in argument.indices
            ),
            line=argument.line,
            col=argument.col,
        )
    if isinstance(argument, DrawArgScalar):
        return LetExprLiteral(
            value=argument.value,
            integral=isinstance(argument.value, int),
            line=argument.line,
            col=argument.col,
        )
    _refuse(
        "parameters",
        cell.name,
        f"{what} in the cell {cell.name!r} gives a parameter as a {argument.kind} "
        f"form; bind it with a `let` and name the binding",
        located(argument),
    )


def _weight_expression(step: ObserveStep) -> LetExprNode | None:
    """An observation's ``weights=`` option as an expression.

    Parameters
    ----------
    step : ObserveStep
        The observation.

    Returns
    -------
    LetExprNode | None
        A variable or a literal, or ``None`` without the option.
    """
    for entry in step.options:
        if entry.key != "weights":
            continue
        if isinstance(entry.value, OptionName):
            return LetExprVar(name=str(entry.value.value), line=entry.line)
        if isinstance(entry.value, OptionNumber):
            return LetExprLiteral(value=entry.value.value, line=entry.line)
    return None


def _refuse(reason: str, cell: str, message: str, at: SourceLocated) -> NoReturn:
    """Refuse a marginalized chain under ``scan:marginal:<reason>:<cell>``.

    Parameters
    ----------
    reason : str
        What the refusal turns on.
    cell : str
        The cell's name.
    message : str
        The diagnostic.
    at : SourceLocated
        The step, block, argument, or declaration refused, whose line
        and column locate the refusal.

    Raises
    ------
    StepResolutionError
        Always.
    """
    raise StepResolutionError(
        "qvr-expand",
        [f"scan:marginal:{reason}:{cell}"],
        explanation=message,
        line=at.line,
        col=at.col,
    )


def _same_object(left: ObjectExpr, right: ObjectExpr) -> bool:
    """Whether two object expressions name one object.

    Parameters
    ----------
    left : ObjectExpr
        One expression.
    right : ObjectExpr
        The other.

    Returns
    -------
    bool
        ``True`` when both name the same declared object or literal,
        wherever in the source each is written.
    """
    if isinstance(left, TypeName) and isinstance(right, TypeName):
        return left.name == right.name
    return _unlocated(left) == _unlocated(right)


type _Field = (
    dx.Model
    | tuple[_Field, ...]
    | list[_Field]
    | Mapping[str, _Field]
    | str
    | int
    | float
    | bool
    | None
)
"""A syntax node, or a value one of its fields holds."""

type _Unlocated = (
    tuple[str, tuple[tuple[str, _Unlocated], ...]]
    | tuple[_Unlocated, ...]
    | dict[str, _Unlocated]
    | str
    | int
    | float
    | bool
    | None
)
"""A syntax node's content with its source positions left out."""


def _unlocated(node: ObjectExpr | _Field) -> _Unlocated:
    """A syntax node's content without the source positions it records.

    Parameters
    ----------
    node : ObjectExpr | _Field
        A node, or a value one of its fields holds.

    Returns
    -------
    _Unlocated
        Its class name and each field but ``line`` and ``col``, the
        nested nodes and sequences in it read the same way.
    """
    if isinstance(node, dx.Model):
        return (
            type(node).__name__,
            tuple(
                (field, _unlocated(getattr(node, field)))
                for field in type(node).__field_specs__
                if field not in _POSITION_FIELDS
            ),
        )
    if isinstance(node, tuple | list):
        return tuple(_unlocated(item) for item in node)
    if isinstance(node, Mapping):
        return {str(key): _unlocated(value) for key, value in node.items()}
    return node


_POSITION_FIELDS = frozenset({"line", "col"})
"""The fields of a syntax node that record where it is written."""


def _describe(step: ProgramStep) -> str:
    """A step's kind as the source spells it.

    Parameters
    ----------
    step : ProgramStep
        The step.

    Returns
    -------
    str
        The keyword that opens the step.
    """
    return {
        "sample_step": "a `sample` step",
        "observe_step": "an `observe` step",
        "marginalize_step": "a `marginalize` block",
        "let_step": "a `let` step",
        "report_step": "a `report` step",
        "call_step": "a call",
        "score_step": "a `score` step",
    }.get(str(step.kind), "a step")


def _line(step: ProgramStep) -> int:
    """The line a step is written on.

    Parameters
    ----------
    step : ProgramStep
        The step.

    Returns
    -------
    int
        Its line, or zero when it carries none.
    """
    line = getattr(step, "line", 0)
    return int(line) if isinstance(line, int) else 0


__all__ = []
