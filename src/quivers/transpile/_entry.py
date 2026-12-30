"""The `transpile` entry point and its backend table.

The table pairs each target key with its renderer, grammar, and support
tier. It lives apart from the package's `__init__` because it imports
every renderer, and the renderers reach the DSL compiler, which itself
imports `quivers.transpile` while initializing.
"""

from __future__ import annotations

from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.modules.parsed import interpret_parsed
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.ast_nodes import (
    LetStep,
    MarginalizeStep,
    Module,
    ProgramDecl,
    ProgramStep,
)
from quivers.dsl.let_expr_traversal import walk_let_expr
from quivers.dsl.qiec_lowering import _check_named_law_calls
from quivers.qiec.families import FAMILIES
from quivers.transpile._api import (
    CHURCH_LIKE,
    PYTHON_DEEP,
    STAN_LIKE,
    UnsupportedConstruct,
)
from quivers.transpile._pipeline import parser_registry
from quivers.transpile._support import unsupported_for
from quivers.transpile.ir import (
    IRDeterministic,
    IRMarginalize,
    IRNode,
    IRProgram,
    IRQiecValueExpr,
    IRReturn,
)
from quivers.transpile.plan import Lower, _TargetPreparation
from quivers.transpile.qiec_ir import IRQiecConstructorValue
from quivers.transpile.renderers._base import _ProgramReturnLayout
from quivers.transpile.renderers._names import refuse_undeclared_names
from quivers.transpile.renderers._ranks import (
    refuse_unaligned_arguments,
    refuse_unbatched_kernel_calls,
)
from quivers.transpile.renderers import (
    BUGSRenderer,
    ChurchRenderer,
    Edward2Renderer,
    GenRenderer,
    JAGSRenderer,
    NumPyroRenderer,
    PyMCRenderer,
    PyroRenderer,
    RendererBase,
    StanRenderer,
    TuringRenderer,
    WebPPLRenderer,
)


_RENDERERS: dict[str, tuple[type[RendererBase], str, frozenset[str]]] = {
    "stan": (StanRenderer, "stan", STAN_LIKE),
    "numpyro": (NumPyroRenderer, "python", PYTHON_DEEP),
    "pyro": (PyroRenderer, "python", PYTHON_DEEP),
    "pymc": (PyMCRenderer, "python", STAN_LIKE),
    "edward2": (Edward2Renderer, "python", STAN_LIKE),
    "turing": (TuringRenderer, "julia", STAN_LIKE),
    "gen": (GenRenderer, "julia", STAN_LIKE),
    "church": (ChurchRenderer, "scheme", CHURCH_LIKE),
    "webppl": (WebPPLRenderer, "javascript", CHURCH_LIKE),
    "bugs": (BUGSRenderer, "bugs", STAN_LIKE),
    "jags": (JAGSRenderer, "jags", STAN_LIKE),
}


def transpile(module: Module, *, target: str) -> bytes:
    """Transpile a QVR module to the named ``target`` backend.

    Parameters
    ----------
    module
        The parsed [`Module`][quivers.dsl.ast_nodes.Module] AST. One that
        declares modules, functors, signatures or type names is interpreted
        first; one that imports another is not enough on its own, and the
        flat program's module takes its place:
        ``interpret_file(path).module``.
    target
        A registered backend key. See
        [`available_targets`][quivers.transpile.available_targets].

    Returns
    -------
    bytes
        The transpiled source bytes.

    Raises
    ------
    UnsupportedConstruct
        If ``target`` is not registered, or if the module contains
        constructs the chosen renderer cannot lower (e.g. a
        non-finite-support marginalize on Stan).
    CompileError
        If the module imports another, or interpretation refuses it.
    """
    return _emit_target(_prepare_target(module, target), target)


def _prepare_target(module: Module, target: str) -> IRProgram:
    """Check and lower the parsed source through the public target route.

    Parameters
    ----------
    module : Module
        The parsed module, including its export and program declarations.
    target : str
        The public backend key.

    Returns
    -------
    IRProgram
        The standalone or probabilistic plan consumed by the emitter.

    Raises
    ------
    UnsupportedConstruct
        If the target or a required construct cannot be lowered.
    """
    plan, _ = _prepare_target_with_qiec(module, target)
    return plan


def _prepare_target_with_qiec(
    module: Module, target: str
) -> tuple[IRProgram, _TargetPreparation]:
    """Return the target IR and the canonical checked QIEC preparation.

    Parameters
    ----------
    module : Module
        The same parsed input passed to public transpilation.
    target : str
        The public backend key.

    Returns
    -------
    tuple[IRProgram, _TargetPreparation]
        The plan and its checked source and discharge in the target namespace.

    Raises
    ------
    UnsupportedConstruct
        If the target or a required construct cannot be lowered.
    """
    if target not in _RENDERERS:
        raise UnsupportedConstruct(
            target,
            [f"target:unknown:{target}:{','.join(sorted(_RENDERERS))}"],
        )
    _, _, support_tier = _RENDERERS[target]
    module = interpret_parsed(module)
    try:
        # A composed deduction is the monolithic deduction it stands for,
        # so every target sees, renders, or refuses exactly that.
        module = compose_deductions(module)
    except CompositionError as error:
        raise QiecDiagnosticError(
            str(error),
            code="qiec-deduction",
            file="<source>",
            line=error.line,
            column=error.col,
        ) from error
    _check_named_law_calls(module, FAMILIES, "<source>")
    unsupported_for(f"qvr-{target}", module, allow=support_tier)
    plan, preparation = Lower()._forward_prepared(module, target=target, optimize=True)
    _refuse_family_value_lets(plan, module, target)
    return plan, preparation


def _refuse_family_value_lets(plan: IRProgram, module: Module, target: str) -> None:
    """Refuse the first let of the plan that binds a value of a declared family.

    A renderer spells a constructor value as a call's argument, through the
    target's QIEC runtime. No target has an expression for one that a let
    binds.

    Parameters
    ----------
    plan : IRProgram
        The target's plan.
    module : Module
        The source it is lowered from, which locates the let.
    target : str
        The backend key.

    Raises
    ------
    UnsupportedConstruct
        If a let binds a constructor value, or an expression holding one.
    """
    pending: list[IRNode] = list(plan.body)
    while pending:
        node = pending.pop(0)
        if isinstance(node, IRMarginalize):
            pending[:0] = node.scope
        elif isinstance(node, IRDeterministic) and any(
            isinstance(item, IRQiecValueExpr)
            and isinstance(item.value, IRQiecConstructorValue)
            for item in walk_let_expr(node.expr)
        ):
            line, col = _let_position(module, plan.name, node.name)
            raise UnsupportedConstruct(
                f"qvr-{target}",
                [f"qiec:family-let:{node.name}:{line}:{col}:{plan.name}"],
            )


def _let_position(module: Module, program: str, name: str) -> tuple[int, int]:
    """Where a program's let step binds a name.

    Parameters
    ----------
    module : Module
        The source module.
    program : str
        The program's name.
    name : str
        The bound name.

    Returns
    -------
    tuple[int, int]
        The step's line and column, or ``(0, 0)`` for a binding the
        lowering made, which no step of the program writes.
    """
    pending: list[ProgramStep] = [
        step
        for statement in module.statements
        if isinstance(statement, ProgramDecl) and statement.name == program
        for step in statement.draws
    ]
    while pending:
        step = pending.pop()
        if isinstance(step, MarginalizeStep):
            pending.extend(step.scope)
        elif isinstance(step, LetStep) and step.name == name:
            return step.line, step.col
    return 0, 0


def _emit_target(ir: IRProgram, target: str) -> bytes:
    """Render and emit an already prepared plan through its registered target.

    Parameters
    ----------
    ir : IRProgram
        The target's checked program or standalone computation plan.
    target : str
        The registered backend key.

    Returns
    -------
    bytes
        Source emitted by the target grammar.
    """
    artifact, _ = _render_target(ir, target)
    return artifact


def _render_target(
    ir: IRProgram, target: str
) -> tuple[bytes, _ProgramReturnLayout | None]:
    """Observe the result coordinates from the renderer that emits the artifact."""
    renderer_cls, grammar, _ = _RENDERERS[target]
    if ir.module is None:
        raise UnsupportedConstruct(f"qvr-{target}", ["program:target-plan-required"])
    refuse_undeclared_names(ir, target)
    refuse_unaligned_arguments(ir, target)
    refuse_unbatched_kernel_calls(ir, target)
    renderer = renderer_cls()
    artifact = bytes(parser_registry().emit_pretty(grammar, renderer.render(ir)))
    return artifact, renderer._program_return_layout


def _emit_target_with_return_layout(
    ir: IRProgram, target: str
) -> tuple[bytes, _ProgramReturnLayout | None]:
    """Require the observed model return to match a unique terminal IR return."""
    artifact, layout = _render_target(ir, target)
    body = ir.body
    returns = tuple(node for node in body if isinstance(node, IRReturn))
    if (
        layout is None
        or len(returns) != 1
        or body[-1] is not returns[0]
        or returns[0].names != layout.names
    ):
        return artifact, None
    return artifact, layout


def available_targets() -> list[str]:
    """List every registered backend, sorted.

    Returns
    -------
    list[str]
        The keys [`transpile`][quivers.transpile.transpile] accepts as
        ``target``.
    """
    return sorted(_RENDERERS)
