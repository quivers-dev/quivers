"""The cell of a marginalized chain, read and lowered for compilation.

A chain's cell binds lets and calls of pure computations around its block.
The checked elaboration runs the cell as a row program, a computation at one
entry and one state, and the compiled runtime lowers the cell's calls against
that row, at the static arguments the chain runs it at. A call is thus
lowered in a cell exactly as in a program's body
([`lower_calls`][quivers.dsl.compiler._call_lowering.lower_calls]), and one
that has no compiled steps leaves the located refusal under which the
scanning program runs its checked computation.
"""

from __future__ import annotations

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.ast_nodes import (
    LetExprNode,
    LetStep,
    MarginalizeStep,
    ProgramDecl,
    ProgramStep,
)
from quivers.dsl.compiler._call_lowering import FirstOrderForms, lower_calls
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.markov_chains import (
    GaussianChain,
    MarkovCell,
    chain_helper,
    chain_row_program,
    gaussian_row,
)
from quivers.qiec.elimination import nodes
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.substitution import (
    StaticSubstitution,
    instantiate_telescope,
    substitute_computation,
    substitute_local,
)
from quivers.qiec.terms import Call, Computation, Local


class ChainRow(ValueModel):
    """The checked row of a chain at the static arguments the chain runs it at.

    Parameters
    ----------
    program : str
        The row program's name.
    statics : StaticSubstitution
        The static argument of each of the row's binders.
    parameters : tuple[Local, ...]
        The row's parameters at those arguments: the entry, the state, and
        the values the scan passes.
    body : Computation
        Its body at those arguments.
    """

    program: str
    statics: StaticSubstitution = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameters: tuple[Local, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class GaussianQuantities(ValueModel):
    """What the Kalman filter of a chain reads from its lowered cell.

    Parameters
    ----------
    chain : GaussianChain
        The transition and observations as the cell writes them, which
        give the form of each spread and which observations are weighted.
    values : dict[str, LetExprNode]
        The expression of each quantity, by the name the row binds it to,
        read after the lowered steps of the cell.
    """

    chain: GaussianChain = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    values: dict[str, LetExprNode] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class ChainCell(ValueModel):
    """A chain's cell with every call of a computation lowered.

    Parameters
    ----------
    declaration : ProgramDecl
        The cell's program.
    cell : MarkovCell
        The cell, its calls lowered to lets.
    row : ChainRow | None
        The checked row, or ``None`` when the module has no checked form.
    extents : dict[str, tuple[int, ...]]
        The extents of each value the row binds, and of each let the
        lowering binds, by name.
    gaussian : GaussianQuantities | None
        The filter's quantities, for a chain with Gaussian messages.
    refusal : CompileError | None
        The located refusal of the first call with no compiled steps.
    """

    declaration: ProgramDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    cell: MarkovCell = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    row: ChainRow | None = dx.field(default=None, opaque=True, extras=OPAQUE_BY_VALUE)
    extents: dict[str, tuple[int, ...]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    gaussian: GaussianQuantities | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    refusal: CompileError | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )


def _called(
    module: QiecModule, body: Computation, name: str
) -> tuple[NamedComputation, StaticSubstitution] | None:
    """The computation a body calls under a name, and its static arguments.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    body : Computation
        The body.
    name : str
        The called computation's name.

    Returns
    -------
    tuple[NamedComputation, StaticSubstitution] | None
        The computation and the static argument of each of its binders, or
        ``None`` when the body does not call it.
    """
    call = next(
        (node for node in nodes(body) if isinstance(node, Call) and node.name == name),
        None,
    )
    if call is None:
        return None
    callee = next(item for item in module.computations if item.id == call.callee)
    return callee, instantiate_telescope(callee.telescope, call.static_arguments)


def chain_row(
    module: QiecModule, computation: NamedComputation, body: Computation, step: str
) -> ChainRow | None:
    """The row of one of a program's marginalized chains.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    computation : NamedComputation
        The scanning program's computation.
    body : Computation
        Its body at the static arguments the program is compiled at.
    step : str
        The name the program binds the chain to.

    Returns
    -------
    ChainRow | None
        The row, or ``None`` when the program has no such chain.
    """
    helper = _called(module, body, chain_helper(computation.name, step))
    if helper is None:
        return None
    recursion, statics = helper
    name = chain_row_program(computation.name, step)
    row = _called(module, substitute_computation(recursion.body, statics), name)
    if row is None:
        return None
    callee, statics = row
    return ChainRow(
        program=name,
        statics=statics,
        parameters=tuple(
            substitute_local(parameter, statics) for parameter in callee.parameters
        ),
        body=substitute_computation(callee.body, statics),
    )


def lower_chain_cell(
    declaration: ProgramDecl,
    cell: MarkovCell,
    gaussian: GaussianChain | None,
    row: ChainRow | None,
    forms: FirstOrderForms | None,
    cards: dict[str, int],
    occupied: set[str],
    extents: dict[str, tuple[int, ...]],
) -> ChainCell:
    """Lower the calls of a chain's cell.

    Parameters
    ----------
    declaration : ProgramDecl
        The cell's program.
    cell : MarkovCell
        The cell, each call bound by a step of its own.
    gaussian : GaussianChain | None
        The transition and observations of a chain with Gaussian messages.
    row : ChainRow | None
        The chain's checked row.
    forms : FirstOrderForms | None
        The forms of the checked module holding the callees.
    cards : dict[str, int]
        The cardinality of every finite object.
    occupied : set[str]
        Every name the cell uses; each name the lowering binds joins it.
    extents : dict[str, tuple[int, ...]]
        The extents of each value the row binds.

    Returns
    -------
    ChainCell
        The lowered cell, with the refusal of the first call that has no
        compiled steps.
    """
    if row is None or forms is None:
        lowered: tuple[ProgramStep, ...] = (*cell.prefix, cell.block)
        refusal, bound = None, {}
    else:
        lowered, refusal, _, bound = lower_calls(
            row.program,
            (*cell.prefix, cell.block),
            forms,
            cards,
            occupied,
            row.statics,
            comprehensions=True,
        )
    block = lowered[-1]
    assert isinstance(block, MarginalizeStep)
    quantities: GaussianQuantities | None = None
    prefix, scope = lowered[:-1], block.scope
    if gaussian is not None:
        names = frozenset(gaussian_row(cell, gaussian).quantities)
        values = {
            step.name: step.value
            for step in (*prefix, *scope)
            if isinstance(step, LetStep) and step.name in names
        }
        prefix, scope = (
            tuple(
                step
                for step in steps
                if not (isinstance(step, LetStep) and step.name in names)
            )
            for steps in (prefix, scope)
        )
        quantities = GaussianQuantities(chain=gaussian, values=values)
    return ChainCell(
        declaration=declaration,
        cell=cell.with_(prefix=prefix, block=block.with_(scope=scope)),
        row=row,
        extents={**extents, **bound},
        gaussian=quantities,
        refusal=refusal,
    )


__all__: list[str] = []
