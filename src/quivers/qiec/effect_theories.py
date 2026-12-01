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
recorded as *assumed* for that handler, never as checked: handler
correctness is undecidable in general [@plotkin2013handling].
"""

from __future__ import annotations

from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.effect_law_schema import EffectEquation, EffectLawObligation
from quivers.qiec.effect_laws import check_finite_effect_law, check_scalar_effect_law
from quivers.qiec.identifiers import EffectInstanceId, HandlerId
from quivers.qiec.laws import FiniteLawLimit, FiniteLawUnsupported
from quivers.qiec.module import QiecModule, _children
from quivers.qiec.polynomial_laws import PolynomialLawLimit, PolynomialLawUnsupported
from quivers.qiec.rational_laws import RationalLawLimit, RationalLawUnsupported
from quivers.qiec.terms import Handle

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
    """

    equation: EffectEquation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler: HandlerId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler_name: str
    status: Literal["checked", "refuted", "assumed"]
    reason: str = ""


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
        pending = [computation.body]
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


def decide(module: QiecModule, obligation: EffectLawObligation) -> TheoryDecision:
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
    handler = next(item for item in module.handlers if item.id == obligation.handler)
    try:
        if obligation.method == "finite":
            finite = check_finite_effect_law(
                module, obligation.equation, obligation.handler
            )
            counterexample = finite.result.counterexample
        else:
            scalar = check_scalar_effect_law(
                module,
                obligation.equation,
                obligation.handler,
                method=obligation.method,
            )
            counterexample = scalar.result.counterexample
    except _UNDECIDED as error:
        return TheoryDecision(
            equation=obligation.equation,
            handler=obligation.handler,
            handler_name=handler.name,
            status="assumed",
            reason=str(error),
        )
    if counterexample is None:
        return TheoryDecision(
            equation=obligation.equation,
            handler=obligation.handler,
            handler_name=handler.name,
            status="checked",
        )
    return TheoryDecision(
        equation=obligation.equation,
        handler=obligation.handler,
        handler_name=handler.name,
        status="refuted",
        reason=str(counterexample),
    )


__all__ = ["TheoryDecision", "decide", "installed_handlers_of"]
