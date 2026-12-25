"""Laws as local effect theories: every installed handler is checked.

An effect equation states what code using an instance relies on, for
example that reading a world model twice reads the same fact. Declared
without a list of handlers, the equation is a *local effect theory* of the
instance [@luksic2020local]: it holds of every handler installed for the
instance anywhere in the module, including handlers that other modules
supply when they link to the code that states it. Each installed handler
is checked, by the finite, polynomial, or rational method the equation
names. A decided counterexample refutes the handler. An equation outside
the decidable fragment, or one whose check exhausts its budget, is
decided as *assumed* for that handler, never as checked: handler
correctness is undecidable in general [@plotkin2013handling]. A source
law with an assumed decision is refused where it is declared, so a law
in a module is checked or refused. A handler generic in its static
parameters is decided at the instantiation every installation for the
instance runs (`quivers.qiec.handler_instances.handler_at_instance`).
"""

from __future__ import annotations

from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.effect_law_schema import EffectEquation, EffectLawObligation
from quivers.qiec.effect_laws import (
    FiniteEffectLawDecision,
    ScalarEffectLawDecision,
    check_finite_effect_law,
    check_scalar_effect_law,
)
from quivers.qiec.handler_instances import (
    HandlerInstantiationError,
    handler_at_instance,
)
from quivers.qiec.identifiers import EffectInstanceId, HandlerId
from quivers.qiec.laws import FiniteLawLimit, FiniteLawUnsupported
from quivers.qiec.module import QiecModule, _children
from quivers.qiec.polynomial_laws import PolynomialLawLimit, PolynomialLawUnsupported
from quivers.qiec.rational_laws import RationalLawLimit, RationalLawUnsupported
from quivers.qiec.effects import HandlerDef
from quivers.qiec.evidence_passing import resumes_in_tail
from quivers.qiec.terms import Handle, Return, Var

_UNDECIDED = (
    FiniteLawUnsupported,
    FiniteLawLimit,
    PolynomialLawUnsupported,
    PolynomialLawLimit,
    RationalLawUnsupported,
    RationalLawLimit,
)


class TheoryDecision(QiecModel):
    """What checking one installed handler against one equation decided.

    Parameters
    ----------
    equation
        The equation.
    handler
        The installed handler.
    handler_name
        Its name, for reports.
    status
        ``"checked"`` when the method decided that the equation holds,
        ``"refuted"`` when it found a counterexample, and ``"assumed"``
        when it could not decide.
    reason
        The counterexample for a refutation, or why the equation is
        assumed; empty when checked.
    evidence
        The method's decision when it decided the equation, either way;
        ``None`` when the equation is assumed.
    """

    equation: EffectEquation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler: HandlerId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler_name: str
    status: Literal["checked", "refuted", "assumed"]
    reason: str = ""
    evidence: FiniteEffectLawDecision | ScalarEffectLawDecision | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )


def installed_handlers_of(
    module: QiecModule, instance: EffectInstanceId
) -> tuple[HandlerId, ...]:
    """Every handler a module installs for one instance, in source order.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    instance : EffectInstanceId
        The instance.

    Returns
    -------
    tuple[HandlerId, ...]
        Each handler installed for the instance by some computation,
        once.
    """
    found: dict[HandlerId, None] = {}
    for computation in module.computations:
        pending: list[QiecModel] = [computation.body]
        ordered: list[HandlerId] = []
        while pending:
            node = pending.pop()
            if isinstance(node, Handle) and node.instance == instance:
                ordered.append(node.handler)
            queue = list(_children(node))
            while queue:
                item = queue.pop()
                if isinstance(item, QiecModel):
                    pending.append(item)
                elif isinstance(item, tuple):
                    queue.extend(item)
        for handler in sorted(ordered, key=str):
            found.setdefault(handler, None)
    return tuple(found)


def _answer_parametric(handler: HandlerDef) -> bool:
    """Whether a handler's behavior does not depend on its answer type.

    Parameters
    ----------
    handler : HandlerDef
        The handler.

    Returns
    -------
    bool
        True for a handler whose clauses resume once in tail position
        without effects, whose input and answer types agree, and whose
        return clause, if any, returns its binder: every clause resumes
        with a reply and nothing reads the answer, so the handler acts the
        same at every answer type.
    """
    if not resumes_in_tail(handler) or handler.input_type != handler.output_type:
        return False
    clause = handler.return_clause
    return clause is None or clause.body == Return(value=Var(local=clause.binder))


def _at_side_type(
    module: QiecModule, obligation: EffectLawObligation, handler: HandlerDef
) -> tuple[QiecModule, EffectLawObligation]:
    """Instantiate an answer-parametric handler at the equation's result type.

    A handler installed around code of one answer type is checked against
    an equation whose sides return another. When the handler does not
    depend on its answer type, checking it at the sides' type checks it at
    every type it is installed at.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    obligation : EffectLawObligation
        The obligation.
    handler : HandlerDef
        The installed handler.

    Returns
    -------
    tuple[QiecModule, EffectLawObligation]
        The module with the instantiated handler added and the obligation
        naming it, or both unchanged when the types already agree or the
        handler depends on its answer type.
    """
    side = next(
        item for item in module.computations if item.id == obligation.equation.left
    )
    answer = side.type.result
    if handler.input_type == answer or not _answer_parametric(handler):
        return module, obligation
    clause = handler.return_clause
    instantiated = handler.with_(
        id=HandlerId.derive("local-theory", str(handler.id), repr(answer)),
        name=f"{handler.name}.at_law",
        input_type=answer,
        output_type=answer,
        return_clause=(
            None
            if clause is None
            else clause.with_(
                binder=clause.binder.with_(type=answer),
                body=Return(value=Var(local=clause.binder.with_(type=answer))),
            )
        ),
    )
    return (
        module.with_(handlers=(*module.handlers, instantiated)),
        obligation.with_(handler=instantiated.id),
    )


def decide_local_theory(
    module: QiecModule, obligation: EffectLawObligation
) -> TheoryDecision:
    """Check one handler against one equation, recording undecided as assumed.

    Parameters
    ----------
    module : QiecModule
        The checked module holding the equation's sides and the handler.
    obligation : EffectLawObligation
        The equation, the handler, and the method.

    Returns
    -------
    TheoryDecision
        The decision.
    """
    installed = next(item for item in module.handlers if item.id == obligation.handler)
    handler = installed
    if handler.telescope:
        # A generic handler is decided at the instantiation every
        # installation for the instance runs (`handler_at_instance`).
        side = next(
            item for item in module.computations if item.id == obligation.equation.left
        )
        instance = next(
            item.entry
            for item in module.instances
            if item.entry.instance == obligation.equation.instance
        )
        try:
            instantiated = handler_at_instance(
                handler, instance.effect, side.type.result
            )
        except HandlerInstantiationError as error:
            return TheoryDecision(
                equation=obligation.equation,
                handler=installed.id,
                handler_name=installed.name,
                status="assumed",
                reason=str(error),
            )
        module = module.with_(handlers=(*module.handlers, instantiated))
        obligation = obligation.with_(handler=instantiated.id)
        handler = instantiated
    module, obligation = _at_side_type(module, obligation, handler)
    evidence: FiniteEffectLawDecision | ScalarEffectLawDecision
    try:
        if obligation.method == "finite":
            evidence = check_finite_effect_law(
                module, obligation.equation, obligation.handler
            )
        else:
            evidence = check_scalar_effect_law(
                module,
                obligation.equation,
                obligation.handler,
                method=obligation.method,
            )
        counterexample = evidence.result.counterexample
    except _UNDECIDED as error:
        return TheoryDecision(
            equation=obligation.equation,
            handler=installed.id,
            handler_name=installed.name,
            status="assumed",
            reason=str(error),
        )
    if counterexample is None:
        return TheoryDecision(
            equation=obligation.equation,
            handler=installed.id,
            handler_name=installed.name,
            status="checked",
            evidence=evidence,
        )
    return TheoryDecision(
        equation=obligation.equation,
        handler=installed.id,
        handler_name=installed.name,
        status="refuted",
        reason=str(counterexample),
        evidence=evidence,
    )


__all__ = ["TheoryDecision", "decide_local_theory", "installed_handlers_of"]
