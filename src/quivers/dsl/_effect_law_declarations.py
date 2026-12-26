"""Resolve authored law declarations against a checked QIEC module."""

from __future__ import annotations

from fractions import Fraction
from typing import Literal, NoReturn

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    Module,
    QiecCheckpointDerivativeDecl,
    QiecComputationDecl,
    QiecBernoulliCompletionDecl,
    QiecEffectLawDecl,
    QiecHandlerInterchangeDecl,
    QiecImplicitDerivativeDecl,
    QiecRationalDerivativeDecl,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.bernoulli_completion import _named_completion_auxiliaries
from quivers.qiec.checkpointing import _checkpoint_chain_length
from quivers.qiec.differentiation import JvpUnsupported
from quivers.qiec.derivative_rule_schema import RationalDerivativeDeclaration
from quivers.qiec.effect_law_schema import EffectEquation, EffectLawObligation
from quivers.qiec.effect_theories import (
    TheoryDecision,
    decide_local_theory,
    installed_handlers_of,
)
from quivers.qiec.handler_instances import handles_instance
from quivers.qiec.handler_interchange import (
    FiniteHandlerInterchange,
    check_finite_handler_interchange,
)
from quivers.qiec.identifiers import ComputationId, EffectId, SiteId
from quivers.qiec.laws import FiniteLawLimit, FiniteLawUnsupported
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.names import split_module
from quivers.qiec.polynomial_laws import PolynomialLawUnsupported, _scalar
from quivers.qiec.types import render_static


class AssumedEffectLaw(dx.Model):
    """An effect law its author takes on trust for one installed handler.

    A law marked ``assumed`` whose method cannot decide it for a handler
    is recorded, never checked, with its location. `qvr check` reports each
    record as an ``assumed-effect-law`` note and `qvr test` as a line.

    Parameters
    ----------
    law : str
        The law's name.
    instance : str
        The instance the law is stated for.
    handler : str
        The handler the law is held to, as written.
    method : {"finite", "polynomial", "rational"}
        The method that cannot decide the law.
    reason : str
        Why the method cannot decide it.
    file : str
        The source file of the law's declaration.
    line : int
        The declaration's 1-based line.
    column : int
        The declaration's 0-based column.
    """

    law: str
    instance: str
    handler: str
    method: Literal["finite", "polynomial", "rational"]
    reason: str
    file: str
    line: int
    column: int

    def statement(self) -> str:
        """The record as one line, as `qvr check` and `qvr test` report it.

        Returns
        -------
        str
            The law, its instance and handler, named as the module that
            declares the law writes them, and why its method cannot decide
            it.
        """
        law, instance, handler = (
            split_module(name)[1] for name in (self.law, self.instance, self.handler)
        )
        return (
            f"effect law {law!r} of instance {instance!r} is assumed "
            f"for handler {handler!r}: the {self.method} method cannot "
            f"decide it: {self.reason}"
        )


class AssumedEffectInterchange(dx.Model):
    """A handler interchange its author takes on trust.

    An interchange marked ``assumed`` that the finite method cannot decide
    is recorded, never checked, with its location. `qvr check` reports each
    record as an ``assumed-effect-interchange`` note and `qvr test` as a
    line.

    Parameters
    ----------
    name : str
        The interchange's name.
    left : str
        The wrapper computation that installs the handlers in one order.
    right : str
        The wrapper computation that installs them in the other order.
    reason : str
        Why the finite method cannot decide it.
    file : str
        The source file of the declaration.
    line : int
        The declaration's 1-based line.
    column : int
        The declaration's 0-based column.
    """

    name: str
    left: str
    right: str
    reason: str
    file: str
    line: int
    column: int

    def statement(self) -> str:
        """The record as one line, as `qvr check` and `qvr test` report it.

        Returns
        -------
        str
            The interchange and its two wrappers, named as the module that
            declares it writes them, and why the finite method cannot
            decide it.
        """
        name, left, right = (
            split_module(item)[1] for item in (self.name, self.left, self.right)
        )
        return (
            f"effect law interchange {name!r} of {left!r} and "
            f"{right!r} is assumed: the finite method cannot decide it: "
            f"{self.reason}"
        )


def assumed_effect_laws(
    source: Module, decisions: tuple[TheoryDecision, ...], file_path: str
) -> tuple[AssumedEffectLaw, ...]:
    """The records of the local theories decided as assumed.

    Parameters
    ----------
    source : Module
        The parsed source the decisions were made for.
    decisions : tuple[TheoryDecision, ...]
        The decisions `_check_effect_laws` returned for it.
    file_path : str
        The source file, for the records' locations.

    Returns
    -------
    tuple[AssumedEffectLaw, ...]
        One record per decision whose status is assumed, in decision order.
    """
    declarations = {
        item.name: item
        for item in source.statements
        if isinstance(item, QiecEffectLawDecl)
    }
    records: list[AssumedEffectLaw] = []
    for decision in decisions:
        if decision.status != "assumed":
            continue
        declaration = declarations[decision.equation.name]
        records.append(
            AssumedEffectLaw(
                law=declaration.name,
                instance=declaration.instance,
                handler=decision.handler_name,
                method=declaration.method,
                reason=decision.reason,
                file=file_path,
                line=declaration.line,
                column=declaration.col,
            )
        )
    return tuple(records)


def _authored_effect_law_obligations(
    source: Module, module: QiecModule, file_path: str
) -> tuple[EffectLawObligation, ...]:
    """Resolve every authored law and its separately requested checks."""
    declarations = tuple(
        item for item in source.statements if isinstance(item, QiecEffectLawDecl)
    )
    if not declarations:
        return ()

    def error(declaration: QiecEffectLawDecl, message: str) -> NoReturn:
        """Locate an invalid reference or duplicate at its law declaration."""
        raise QiecDiagnosticError(
            f"effect law `{declaration.name}` {message}",
            code="qiec-effect-law",
            file=file_path,
            line=declaration.line,
            column=declaration.col,
        )

    named_sides = {
        item.name for item in source.statements if isinstance(item, QiecComputationDecl)
    }
    computations = {
        item.name: item.id for item in module.computations if item.name in named_sides
    }
    effects = {item.ref.id: item for item in module.effects}
    instances = {item.name: item.entry for item in module.instances}
    handlers = {item.name: item for item in module.handlers}
    by_id = {item.id: item for item in module.handlers}
    used: set[tuple[EffectId, str]] = set()
    obligations: list[EffectLawObligation] = []
    for declaration in declarations:
        instance = instances.get(declaration.instance)
        if instance is None:
            error(declaration, f"names unknown instance `{declaration.instance}`")
        effect = effects.get(instance.effect.id)
        if effect is None:
            error(declaration, "requires an authored effect interface")
        key = effect.ref.id, declaration.name
        if key in used:
            error(declaration, f"is already declared for effect `{effect.ref.name}`")
        used.add(key)
        left, right = (
            computations.get(declaration.left),
            computations.get(declaration.right),
        )
        if left is None:
            error(declaration, f"names unknown left computation `{declaration.left}`")
        if right is None:
            error(declaration, f"names unknown right computation `{declaration.right}`")
        available = {item.name: item.id for item in effect.operations}
        unknown = tuple(
            name for name in declaration.operations if name not in available
        )
        if unknown:
            error(
                declaration,
                f"names unknown operations of `{effect.ref.name}`: {', '.join(unknown)}",
            )
        if not declaration.operations or len(set(declaration.operations)) != len(
            declaration.operations
        ):
            error(declaration, "needs distinct operations")
        if len(set(declaration.handlers)) != len(declaration.handlers):
            error(declaration, "needs distinct handlers")
        equation = EffectEquation(
            effect.ref.id,
            declaration.name,
            instance.instance,
            tuple(available[name] for name in declaration.operations),
            left,
            right,
        )
        # A law without handlers is a local theory of the instance: every
        # handler installed for it is held to the law.
        named = declaration.handlers or tuple(
            by_id[identity].name
            for identity in installed_handlers_of(module, instance.instance)
        )
        for name in named:
            handler = handlers.get(name)
            if handler is None:
                error(declaration, f"names unknown handler `{name}`")
            if not handles_instance(handler, instance.effect):
                error(
                    declaration,
                    f"names handler `{name}`, which handles "
                    f"{render_static(handler.effect)}, at an instance of "
                    f"{render_static(instance.effect)}: no instantiation of the "
                    "handler handles the instance",
                )
            obligations.append(
                EffectLawObligation(
                    equation=equation, handler=handler.id, method=declaration.method
                )
            )
    return tuple(obligations)


def _check_effect_laws(
    source: Module, module: QiecModule, file_path: str
) -> tuple[TheoryDecision, ...]:
    """Decide every authored effect law for each handler it is held to.

    A law is a claim wherever it is written. A law that lists its handlers
    is held to each of them; a law that lists none is a local theory of
    its instance, held to every handler installed for it.

    Parameters
    ----------
    source : Module
        The parsed source.
    module : QiecModule
        The checked module.
    file_path : str
        The source file, for diagnostics.

    Returns
    -------
    tuple[TheoryDecision, ...]
        One decision per law and handler, in declaration order: checked,
        or assumed for a law its author marks ``assumed`` that the method
        cannot decide.

    Raises
    ------
    QiecDiagnosticError
        With code ``qiec-effect-law`` at the law, when a handler refutes
        it, marked or not, or when the law's method cannot decide it for a
        handler and the law is not marked ``assumed``.
    """
    declarations = {
        item.name: item
        for item in source.statements
        if isinstance(item, QiecEffectLawDecl)
    }
    if not declarations:
        return ()
    decisions: list[TheoryDecision] = []
    for obligation in _authored_effect_law_obligations(source, module, file_path):
        declaration = declarations[obligation.equation.name]
        decision = decide_local_theory(module, obligation)
        held = "listed" if declaration.handlers else "installed"
        if decision.status == "assumed" and not declaration.assumed:
            raise QiecDiagnosticError(
                f"effect law `{declaration.name}` of instance "
                f"`{declaration.instance}` cannot be decided for the {held} "
                f"handler `{decision.handler_name}` by the {obligation.method} "
                f"method: {decision.reason}; a law the compiler cannot decide "
                "may be stated as an axiom by adding `assumed` to its options",
                code="qiec-effect-law",
                file=file_path,
                line=declaration.line,
                column=declaration.col,
            )
        if decision.status == "refuted":
            raise QiecDiagnosticError(
                f"effect law `{declaration.name}` of instance "
                f"`{declaration.instance}` is refuted by the {held} handler "
                f"`{decision.handler_name}`: {decision.reason}",
                code="qiec-effect-law",
                file=file_path,
                line=declaration.line,
                column=declaration.col,
            )
        decisions.append(decision)
    return tuple(decisions)


def _authored_effect_interchanges(
    source: Module, module: QiecModule, file_path: str
) -> tuple[tuple[str, FiniteHandlerInterchange], ...]:
    """Resolve module-local interchange names to exact checked wrapper pairs."""
    declarations = tuple(
        item
        for item in source.statements
        if isinstance(item, QiecHandlerInterchangeDecl)
    )
    if not declarations:
        return ()

    def error(declaration: QiecHandlerInterchangeDecl, message: str) -> NoReturn:
        """Locate a malformed claim at its authored declaration."""
        raise QiecDiagnosticError(
            f"effect law interchange `{declaration.name}` {message}",
            code="qiec-effect-interchange",
            file=file_path,
            line=declaration.line,
            column=declaration.col,
        )

    named_sides = {
        item.name for item in source.statements if isinstance(item, QiecComputationDecl)
    }
    computations = {
        item.name: item.id for item in module.computations if item.name in named_sides
    }
    used: set[str] = set()
    statements: list[tuple[str, FiniteHandlerInterchange]] = []
    for declaration in declarations:
        if declaration.name in used:
            error(declaration, "is already declared")
        used.add(declaration.name)
        left = computations.get(declaration.left)
        right = computations.get(declaration.right)
        if left is None:
            error(declaration, f"names unknown wrapper `{declaration.left}`")
        if right is None:
            error(declaration, f"names unknown wrapper `{declaration.right}`")
        if left == right:
            error(declaration, "needs two distinct wrappers")
        statements.append(
            (declaration.name, FiniteHandlerInterchange(left=left, right=right))
        )
    return tuple(statements)


def _check_effect_interchanges(
    source: Module, module: QiecModule, file_path: str
) -> tuple[AssumedEffectInterchange, ...]:
    """Decide every authored handler interchange.

    An interchange is a stated law like any other: the finite method
    decides it with its default bounds, a refuted one is refused, and one
    the method cannot decide is refused unless its author marks it
    ``assumed``. A marked interchange the method decides is decided.

    Parameters
    ----------
    source : Module
        The parsed source.
    module : QiecModule
        The checked module.
    file_path : str
        The source file, for diagnostics and records.

    Returns
    -------
    tuple[AssumedEffectInterchange, ...]
        One record per marked interchange the method cannot decide, in
        declaration order.

    Raises
    ------
    QiecDiagnosticError
        With code ``qiec-effect-interchange`` at the declaration, when the
        finite method refutes an interchange, marked or not, or cannot
        decide one that is not marked ``assumed``; and as
        `_authored_effect_interchanges` raises for a malformed claim.
    """
    declarations = {
        item.name: item
        for item in source.statements
        if isinstance(item, QiecHandlerInterchangeDecl)
    }

    def refuse(declaration: QiecHandlerInterchangeDecl, message: str) -> NoReturn:
        """Refuse an interchange at its declaration.

        Parameters
        ----------
        declaration : QiecHandlerInterchangeDecl
            The declaration refused.
        message : str
            What the finite method found.

        Raises
        ------
        QiecDiagnosticError
            Always.
        """
        raise QiecDiagnosticError(
            f"effect law interchange `{declaration.name}` of "
            f"`{declaration.left}` and `{declaration.right}` {message}",
            code="qiec-effect-interchange",
            file=file_path,
            line=declaration.line,
            column=declaration.col,
        )

    records: list[AssumedEffectInterchange] = []
    for name, statement in _authored_effect_interchanges(source, module, file_path):
        declaration = declarations[name]
        try:
            decision = check_finite_handler_interchange(module, statement)
        except (FiniteLawUnsupported, FiniteLawLimit) as error:
            if not declaration.assumed:
                refuse(
                    declaration,
                    f"cannot be decided by the finite method: {error}; an "
                    "interchange the compiler cannot decide may be stated as "
                    "an axiom by adding `assumed` to its options",
                )
            records.append(
                AssumedEffectInterchange(
                    name=declaration.name,
                    left=declaration.left,
                    right=declaration.right,
                    reason=str(error),
                    file=file_path,
                    line=declaration.line,
                    column=declaration.col,
                )
            )
            continue
        if decision.counterexample is not None:
            refuse(declaration, f"is refuted: {decision.counterexample}")
    return tuple(records)


def _authored_bernoulli_completions(
    source: Module, module: QiecModule, file_path: str
) -> dict[str, tuple[ComputationId, tuple[tuple[SiteId, Fraction], ...]]]:
    """Bind each source declaration to one checked branch and its arm sites.

    Parameters
    ----------
    source : Module
        The parsed source containing the completion declarations.
    module : QiecModule
        The checked executable projection of the source.
    file_path : str
        The file name for source diagnostics.

    Returns
    -------
    dict
        The named source owners and the fixed probabilities at their nominal sites.

    Raises
    ------
    QiecDiagnosticError
        If the declaration cannot bind its two auxiliaries to the checked fragment.
    """
    declarations = tuple(
        item
        for item in source.statements
        if isinstance(item, QiecBernoulliCompletionDecl)
    )
    if not declarations:
        return {}

    def error(declaration: QiecBernoulliCompletionDecl, message: str) -> NoReturn:
        """Locate a failed binding at the authored completion.

        Parameters
        ----------
        declaration : QiecBernoulliCompletionDecl
            The original declaration and its location.
        message : str
            The reason its nominal binding fails.

        Raises
        ------
        QiecDiagnosticError
            Always, at the authored declaration.
        """
        raise QiecDiagnosticError(
            f"effect law completion `{declaration.name}` {message}",
            code="qiec-effect-completion",
            file=file_path,
            line=declaration.line,
            column=declaration.col,
        )

    authored = {
        item.name for item in source.statements if isinstance(item, QiecComputationDecl)
    }
    owners = {
        item.name: item.id for item in module.computations if item.name in authored
    }
    claims: dict[str, tuple[ComputationId, tuple[tuple[SiteId, Fraction], ...]]] = {}
    for declaration in declarations:
        if declaration.name in claims:
            error(declaration, "is already declared")
        computation = owners.get(declaration.computation)
        if computation is None:
            error(
                declaration,
                f"names unknown authored computation `{declaration.computation}`",
            )
        try:
            sites = _named_completion_auxiliaries(
                module,
                computation,
                tuple(zip(declaration.sites, declaration.probabilities, strict=True)),
            )
        except (ValueError, JvpUnsupported) as exc:
            error(declaration, str(exc))
        claims[declaration.name] = computation, sites
    return claims


def _authored_checkpoint_derivatives(
    source: Module, module: QiecModule, file_path: str
) -> dict[str, tuple[NamedComputation, NamedComputation, int]]:
    """Bind each authored checkpoint to its verified source iteration.

    Parameters
    ----------
    source : Module
        The parsed source owning the declarations and definitions.
    module : QiecModule
        The checked module lowered from the source.
    file_path : str
        The file name used in source diagnostics.

    Returns
    -------
    dict
        Each named primal, transition and derived iteration count.

    Raises
    ------
    QiecDiagnosticError
        If a declaration uses an unowned computation or fails the chain check.
    """
    declarations = tuple(
        item
        for item in source.statements
        if isinstance(item, QiecCheckpointDerivativeDecl)
    )
    if not declarations:
        return {}

    def error(declaration: QiecCheckpointDerivativeDecl, message: str) -> NoReturn:
        """Report an invalid checkpoint at its authored location."""
        raise QiecDiagnosticError(
            f"effect law checkpoint derivative `{declaration.name}` {message}",
            code="qiec-effect-checkpoint-derivative",
            file=file_path,
            line=declaration.line,
            column=declaration.col,
        )

    authored = {
        item.name for item in source.statements if isinstance(item, QiecComputationDecl)
    }
    computations = {
        item.name: item for item in module.computations if item.name in authored
    }
    claims: dict[str, tuple[NamedComputation, NamedComputation, int]] = {}
    for declaration in declarations:
        if declaration.name in claims:
            error(declaration, "is already declared")
        primal = computations.get(declaration.primal)
        transition = computations.get(declaration.transition)
        if primal is None:
            error(
                declaration, f"names unknown primal computation `{declaration.primal}`"
            )
        if transition is None:
            error(
                declaration,
                f"names unknown transition computation `{declaration.transition}`",
            )
        try:
            steps = _checkpoint_chain_length(primal, transition)
        except JvpUnsupported as problem:
            error(declaration, str(problem))
        claims[declaration.name] = primal, transition, steps
    return claims


def _authored_implicit_derivatives(
    source: Module, module: QiecModule, file_path: str
) -> dict[str, tuple[NamedComputation, NamedComputation]]:
    """Bind implicit derivative claims to the module's checked scalar definitions.

    Parameters
    ----------
    source : Module
        The parsed source owning the claims and definitions.
    module : QiecModule
        The checked module lowered from the source.
    file_path : str
        The file name used in a source diagnostic.

    Returns
    -------
    dict
        The ordered primal and residual for each named claim.

    Raises
    ------
    QiecDiagnosticError
        If a claim is duplicated or names an unsuitable definition.
    """
    declarations = tuple(
        item
        for item in source.statements
        if isinstance(item, QiecImplicitDerivativeDecl)
    )
    if not declarations:
        return {}

    def error(declaration: QiecImplicitDerivativeDecl, message: str) -> NoReturn:
        """Report an invalid claim at its authored location."""
        raise QiecDiagnosticError(
            f"effect law implicit derivative `{declaration.name}` {message}",
            code="qiec-effect-implicit-derivative",
            file=file_path,
            line=declaration.line,
            column=declaration.col,
        )

    authored = {
        item.name for item in source.statements if isinstance(item, QiecComputationDecl)
    }
    computations = {
        item.name: item for item in module.computations if item.name in authored
    }
    claims: dict[str, tuple[NamedComputation, NamedComputation]] = {}
    for declaration in declarations:
        if declaration.name in claims:
            error(declaration, "is already declared")
        primal = computations.get(declaration.primal)
        residual = computations.get(declaration.residual)
        if primal is None:
            error(
                declaration, f"names unknown primal computation `{declaration.primal}`"
            )
        if residual is None:
            error(
                declaration,
                f"names unknown residual computation `{declaration.residual}`",
            )
        try:
            _scalar(primal)
            _scalar(residual)
        except PolynomialLawUnsupported as problem:
            error(declaration, str(problem))
        if len(residual.parameters) != len(primal.parameters) + 1:
            error(declaration, "needs the root followed by the primal parameters")
        claims[declaration.name] = primal, residual
    return claims


def _authored_derivative_rules(
    source: Module, module: QiecModule, file_path: str
) -> dict[str, RationalDerivativeDeclaration]:
    """Bind module-local derivative claims to authored computation IDs.

    Parameters
    ----------
    source : Module
        The parsed source containing the derivative claims and computations.
    module : QiecModule
        The checked module lowered from that source.
    file_path : str
        The file name recorded on a source diagnostic.

    Returns
    -------
    dict of str to RationalDerivativeDeclaration
        Each named derivative claim bound to the checked computations.
    """
    declarations = tuple(
        item
        for item in source.statements
        if isinstance(item, QiecRationalDerivativeDecl)
    )
    if not declarations:
        return {}

    def error(declaration: QiecRationalDerivativeDecl, message: str) -> NoReturn:
        """Locate an invalid claim at its authored declaration.

        Parameters
        ----------
        declaration : QiecRationalDerivativeDecl
            The source claim carrying the diagnostic location.
        message : str
            The reason the declaration fails nominal resolution.

        Raises
        ------
        QiecDiagnosticError
            Always, at the location of the offending claim.
        """
        raise QiecDiagnosticError(
            f"effect law derivative `{declaration.name}` {message}",
            code="qiec-effect-derivative",
            file=file_path,
            line=declaration.line,
            column=declaration.col,
        )

    def resolve(
        declaration: QiecRationalDerivativeDecl, name: str, role: str
    ) -> ComputationId:
        """Look up an authored computation in the checked module.

        Parameters
        ----------
        declaration : QiecRationalDerivativeDecl
            The source claim naming the computation.
        name : str
            The checked computation's source name.
        role : str
            The primal or derivative position for the diagnostic.

        Returns
        -------
        ComputationId
            The checked identity of the computation.
        """
        identifier = computations.get(name)
        if identifier is None:
            error(declaration, f"names unknown {role} computation `{name}`")
        return identifier

    authored = {
        item.name for item in source.statements if isinstance(item, QiecComputationDecl)
    }
    computations = {
        item.name: item.id for item in module.computations if item.name in authored
    }
    rules: dict[str, RationalDerivativeDeclaration] = {}
    for declaration in declarations:
        if declaration.name in rules:
            error(declaration, "is already declared")
        if declaration.jvp is None and declaration.vjp is None:
            error(declaration, "needs a JVP or VJP")
        rules[declaration.name] = RationalDerivativeDeclaration(
            primal=resolve(declaration, declaration.primal, "primal"),
            jvp=None
            if declaration.jvp is None
            else resolve(declaration, declaration.jvp, "JVP"),
            vjp=None
            if declaration.vjp is None
            else tuple(resolve(declaration, name, "VJP") for name in declaration.vjp),
        )
    return rules
