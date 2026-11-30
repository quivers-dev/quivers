"""Bind authored estimator choices to original checked Random requests."""

from __future__ import annotations

from typing import NoReturn

from quivers.dsl.ast_nodes import (
    Module,
    QiecComputationDecl,
    QiecSiteEstimatorDecl,
    QiecSiteEstimatorsDecl,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.bernoulli_estimators import _check_request as _check_bernoulli_request
from quivers.qiec.builtins import RANDOM, RANDOM_SAMPLE
from quivers.qiec.contracts import SiteEstimator
from quivers.qiec.differentiation import JvpUnsupported
from quivers.qiec.discharge import _subterms
from quivers.qiec.effects import EffectRequest
from quivers.qiec.families import FAMILIES
from quivers.qiec.identifiers import EffectInstanceId, SiteId
from quivers.qiec.module import QiecModule
from quivers.qiec.normal_pathwise import _check_request as _check_normal_request
from quivers.qiec.terms import Computation, DistributionValue, Perform, SiteValue


def _check_score_request(request: EffectRequest, instance: EffectInstanceId) -> None:
    """Select the score rule from the checked nominal distribution."""
    distribution = request.arguments[1]
    if (
        isinstance(distribution, DistributionValue)
        and distribution.family == FAMILIES["Normal"].id
    ):
        _check_normal_request(request, instance)
    else:
        _check_bernoulli_request(request, instance)


_SITE_ESTIMATOR_CHECKS = {
    "enumerate": _check_bernoulli_request,
    "score": _check_score_request,
    "measure": _check_bernoulli_request,
    "reparam": _check_normal_request,
}


def _literal_samples(body: Computation) -> dict[str, list[EffectRequest]]:
    """Index original direct Random requests within one checked body.

    Parameters
    ----------
    body : Computation
        The checked source body that lexically owns the requests.

    Returns
    -------
    dict of str to list of EffectRequest
        The actual requests for each literal label, without following calls
        or installed handlers to other declarations.
    """
    samples: dict[str, list[EffectRequest]] = {}
    for term in _subterms(body):
        if not isinstance(term, Perform):
            continue
        request = term.request
        if (
            request.effect == RANDOM
            and request.operation == RANDOM_SAMPLE
            and request.origin.relation == "preserve"
            and isinstance(label := request.arguments[0], SiteValue)
        ):
            samples.setdefault(label.label, []).append(request)
    return samples


def _authored_site_estimators(
    source: Module, module: QiecModule, file_path: str
) -> dict[str, tuple[SiteEstimator, ...]]:
    """Resolve and statically check each authored estimator assignment.

    Parameters
    ----------
    source : Module
        The parsed source containing the assignments and computations.
    module : QiecModule
        The checked executable module lowered from that source.
    file_path : str
        The path recorded on a source diagnostic.

    Returns
    -------
    dict of str to tuple of SiteEstimator
        Original site identities and their methods by lexical computation.
        Each group retains the source's declaration order.
    """
    declarations = tuple(
        (group.computation, row)
        for group in source.statements
        if isinstance(group, QiecSiteEstimatorsDecl)
        for row in group.estimators
    )
    if not declarations:
        return {}

    def error(declaration: QiecSiteEstimatorDecl, message: str) -> NoReturn:
        """Locate an invalid assignment at its source declaration.

        Parameters
        ----------
        declaration : QiecSiteEstimatorDecl
            The assignment carrying the diagnostic location.
        message : str
            The reason the lexical binding or policy fails.

        Raises
        ------
        QiecDiagnosticError
            Always, at the location of the offending assignment.
        """
        raise QiecDiagnosticError(
            f"site estimator `{declaration.name}` {message}",
            code="qiec-site-estimator",
            file=file_path,
            line=declaration.line,
            column=declaration.col,
        )

    authored = {
        item.name for item in source.statements if isinstance(item, QiecComputationDecl)
    }
    owners = {
        item.name: item.body for item in module.computations if item.name in authored
    }
    indices: dict[str, dict[str, list[EffectRequest]]] = {}
    names: set[str] = set()
    sites: set[SiteId] = set()
    policies: dict[str, list[SiteEstimator]] = {}
    for computation, declaration in declarations:
        if declaration.name in names:
            error(declaration, "is already declared")
        names.add(declaration.name)
        body = owners.get(computation)
        if body is None:
            error(declaration, f"names unknown authored computation `{computation}`")
        if computation not in indices:
            indices[computation] = _literal_samples(body)
        matches = indices[computation].get(declaration.site)
        if not matches:
            error(
                declaration,
                f"names no literal site {declaration.site!r} in `{computation}`",
            )
        if len(matches) != 1:
            error(
                declaration,
                f"has ambiguous site {declaration.site!r} in `{computation}`",
            )
        request = matches[0]
        site = request.origin.static_site
        if site in sites:
            error(declaration, f"repeats the policy for site {declaration.site!r}")
        method = declaration.estimator
        check = _SITE_ESTIMATOR_CHECKS.get(method)
        if check is None:
            error(declaration, f"names unsupported method {method!r}")
        try:
            check(request, request.instance)
        except JvpUnsupported as exc:
            error(declaration, f"cannot use {method!r} at {declaration.site!r}: {exc}")
        sites.add(site)
        policies.setdefault(computation, []).append(
            SiteEstimator(site=site, estimator=method)
        )
    return {name: tuple(group) for name, group in policies.items()}


__all__ = []
