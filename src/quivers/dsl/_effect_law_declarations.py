"""Resolve authored law declarations against a checked QIEC module."""

from __future__ import annotations

from fractions import Fraction
from typing import NoReturn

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
from quivers.qiec.handler_interchange import FiniteHandlerInterchange
from quivers.qiec.identifiers import ComputationId, EffectId, SiteId
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.polynomial_laws import PolynomialLawUnsupported, _scalar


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
        if not declaration.handlers or len(set(declaration.handlers)) != len(
            declaration.handlers
        ):
            error(declaration, "needs distinct handlers")
        equation = EffectEquation(
            effect.ref.id,
            declaration.name,
            instance.instance,
            tuple(available[name] for name in declaration.operations),
            left,
            right,
        )
        for name in declaration.handlers:
            handler = handlers.get(name)
            if handler is None:
                error(declaration, f"names unknown handler `{name}`")
            if handler.effect != instance.effect:
                error(
                    declaration,
                    f"names handler `{name}` for a different effect application",
                )
            obligations.append(
                EffectLawObligation(
                    equation=equation, handler=handler.id, method=declaration.method
                )
            )
    return tuple(obligations)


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
