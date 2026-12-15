"""Bayesian model comparison across the arms of an experiment's sweep.

An ``evidence`` clause whose comparison block names ``compare = M`` treats
the arms of sweep ``M`` as competing models of the same data. Each point's
record holds the estimator's log evidence :math:`\\log p(y \\mid m)`; the
points that agree on every other sweep form one comparison. With
``units = U`` the arms of sweep ``U`` are the units (subjects, sessions) of
a group study, each with its own data, and the comparison is over the
matrix :math:`L_{nk} = \\log p(y_n \\mid m_k)`.

Fixed effects assume one model generated every unit. The group log
evidence of model :math:`k` is :math:`\\sum_n L_{nk}`, its log Bayes factor
against the first arm the difference of these sums, and its posterior
probability

.. math::

    p(m_k \\mid y) = \\frac{\\pi_k \\exp \\sum_n L_{nk}}
        {\\sum_j \\pi_j \\exp \\sum_n L_{nj}}

for prior probabilities :math:`\\pi` (``prior``, uniform by default).

Random effects let each unit's model be drawn from frequencies
:math:`r \\sim \\mathrm{Dirichlet}(\\alpha_0)`, with :math:`\\alpha_0` the
``prior`` counts (ones by default). The variational posterior
:math:`q(r) = \\mathrm{Dirichlet}(\\alpha)` of
[Stephan et al. (2009)](https://doi.org/10.1016/j.neuroimage.2009.03.025)
is the fixed point of

.. math::

    g_{nk} \\propto \\exp\\bigl(L_{nk} + \\psi(\\alpha_k) - \\psi(\\textstyle\\sum_j
        \\alpha_j)\\bigr), \\qquad \\alpha = \\alpha_0 + \\sum_n g_{n\\cdot}.

The record reports the expected frequencies :math:`\\alpha / \\sum_j
\\alpha_j`, the exceedance probabilities :math:`\\varphi_k = q(r_k > r_j\\
\\forall j \\ne k)`, the Bayesian omnibus risk :math:`\\mathrm{BOR} = 1 /
(1 + e^{F_1 - F_0})` that the frequencies are all equal, and the protected
exceedance probabilities :math:`(1 - \\mathrm{BOR}) \\varphi_k +
\\mathrm{BOR} / K` of
[Rigoux et al. (2014)](https://doi.org/10.1016/j.neuroimage.2013.08.065).
Here :math:`F_1` is the variational free energy of the random-effects
model and :math:`F_0 = \\sum_n \\log \\frac{1}{K} \\sum_k e^{L_{nk}}` the
log evidence of the null whose frequencies are all :math:`1/K`.

A Dirichlet vector is a vector of independent gamma variates divided by
their sum, so

.. math::

    \\varphi_k = \\int_0^\\infty f_{\\Gamma}(x; \\alpha_k)
        \\prod_{j \\ne k} F_{\\Gamma}(x; \\alpha_j)\\, dx,

which is computed by composite Simpson quadrature with the regularized
incomplete gamma function, so the exceedance probabilities are
deterministic and need no sampling.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import cast

import didactic.api as dx
import torch

from quivers.experiments.errors import ExperimentError
from quivers.experiments.plan import ExperimentPlan, PlannedEvidence, PointValue
from quivers.experiments.runner import PointRun
from quivers.qiec.content_hash import CoreJson, tagged_digest
from quivers.qiec.serialization import JsonValue

_VB_TOLERANCE = 1e-12
"""The largest change of a Dirichlet count at the fixed point."""

_VB_ITERATIONS = 100_000
"""The most fixed-point iterations before the scheme is refused."""

_SIMPSON_INTERVALS = 1 << 16
"""Intervals of the exceedance quadrature (an even number)."""


class RandomEffects(dx.Model):
    """The random-effects comparison of models across units.

    Parameters
    ----------
    alpha : tuple[float, ...]
        The counts of the variational Dirichlet posterior of the model
        frequencies.
    frequencies : tuple[float, ...]
        The expected frequencies, ``alpha / sum(alpha)``.
    assignments : tuple[tuple[float, ...], ...]
        Each unit's posterior probability of each model.
    exceedance : tuple[float, ...]
        The probability that each model is the most frequent.
    protected_exceedance : tuple[float, ...]
        The exceedance probabilities discounted by the omnibus risk.
    omnibus_risk : float
        The posterior probability that every frequency is ``1/K``.
    free_energy : float
        The variational free energy of the random-effects model.
    null_free_energy : float
        The log evidence of the null of equal frequencies.
    iterations : int
        The fixed-point iterations taken.
    """

    alpha: tuple[float, ...]
    frequencies: tuple[float, ...]
    assignments: tuple[tuple[float, ...], ...]
    exceedance: tuple[float, ...]
    protected_exceedance: tuple[float, ...]
    omnibus_risk: float
    free_energy: float
    null_free_energy: float
    iterations: int


class EvidenceComparison(dx.Model):
    """One comparison of models by their evidence.

    Parameters
    ----------
    estimator : str
        The evidence estimator.
    compare : str
        The sweep whose arms are the models.
    models : tuple[str, ...]
        The arms, as canonical JSON, in sweep order.
    units : str | None
        The sweep whose arms are the units, or None.
    unit_values : tuple[str, ...]
        The units' arms, as canonical JSON; empty without units.
    given : tuple[PointValue, ...]
        The values of the other sweeps the compared points share.
    points : tuple[tuple[str, ...], ...]
        The hash of the point of each unit (row) and model (column).
    log_evidence : tuple[tuple[float, ...], ...]
        The log evidence of each unit (row) under each model (column).
    group_log_evidence : tuple[float, ...]
        Each model's log evidence summed over units.
    log_bayes_factors : tuple[float, ...]
        Each model's group log evidence less the first model's.
    posterior : tuple[float, ...]
        The fixed-effects posterior probability of each model.
    random_effects : RandomEffects | None
        The random-effects comparison, when units are compared.
    hash : str
        The digest of the points' hashes, the estimator, and the prior.
    """

    estimator: str
    compare: str
    models: tuple[str, ...]
    units: str | None
    unit_values: tuple[str, ...]
    given: tuple[PointValue, ...]
    points: tuple[tuple[str, ...], ...]
    log_evidence: tuple[tuple[float, ...], ...]
    group_log_evidence: tuple[float, ...]
    log_bayes_factors: tuple[float, ...]
    posterior: tuple[float, ...]
    random_effects: RandomEffects | None = None
    hash: str

    def to_json(self) -> dict[str, JsonValue]:
        """The comparison as a JSON object.

        Returns
        -------
        dict[str, JsonValue]
            Every field, with arm values decoded from their JSON text.
        """
        effects = self.random_effects
        return {
            "estimator": self.estimator,
            "compare": self.compare,
            "models": [json.loads(item) for item in self.models],
            "units": self.units,
            "unit_values": [json.loads(item) for item in self.unit_values],
            "given": {item.name: json.loads(item.value) for item in self.given},
            "points": [list(row) for row in self.points],
            "log_evidence": [list(row) for row in self.log_evidence],
            "group_log_evidence": list(self.group_log_evidence),
            "log_bayes_factors": list(self.log_bayes_factors),
            "posterior": list(self.posterior),
            "random_effects": None
            if effects is None
            else {
                "alpha": list(effects.alpha),
                "frequencies": list(effects.frequencies),
                "assignments": [list(row) for row in effects.assignments],
                "exceedance": list(effects.exceedance),
                "protected_exceedance": list(effects.protected_exceedance),
                "omnibus_risk": effects.omnibus_risk,
                "free_energy": effects.free_energy,
                "null_free_energy": effects.null_free_energy,
                "iterations": effects.iterations,
            },
            "hash": self.hash,
        }


def exceedance_probabilities(alpha: torch.Tensor) -> torch.Tensor:
    """The probability that each Dirichlet coordinate is the largest.

    The integral over :math:`x` is taken in :math:`u = \\log x`, where the
    integrand :math:`e^{\\alpha_k u - e^u} / \\Gamma(\\alpha_k) \\prod_{j \\ne
    k} F_\\Gamma(e^u; \\alpha_j)` is smooth for every positive count and
    decays like :math:`e^{u \\sum_j \\alpha_j}` as :math:`u \\to -\\infty`
    and doubly exponentially as :math:`u \\to \\infty`.

    Parameters
    ----------
    alpha : torch.Tensor
        Positive Dirichlet counts, shape ``(K,)``.

    Returns
    -------
    torch.Tensor
        ``P(r_k > r_j for all j != k)`` for each ``k``, float64.
    """
    alpha = alpha.to(torch.float64)
    largest = float(alpha.max())
    lower = -60.0 / float(alpha.sum())
    upper = math.log(largest + 40.0 * math.sqrt(largest) + 60.0)
    u = torch.linspace(lower, upper, _SIMPSON_INTERVALS + 1, dtype=torch.float64)
    weights = torch.ones_like(u)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    weights = weights * ((upper - lower) / _SIMPSON_INTERVALS / 3.0)
    x = torch.exp(u).unsqueeze(1)
    density = torch.exp(alpha * u.unsqueeze(1) - x - torch.lgamma(alpha))
    cdf = torch.special.gammainc(alpha.unsqueeze(0), x)
    count = int(alpha.shape[0])
    own = torch.eye(count, dtype=torch.bool)
    others = torch.where(own, 1.0, cdf.unsqueeze(1).expand(-1, count, count)).prod(
        dim=2
    )
    return (weights.unsqueeze(1) * density * others).sum(dim=0)


def _random_effects(log_evidence: torch.Tensor, alpha0: torch.Tensor) -> RandomEffects:
    """Variational random-effects Bayesian model selection.

    Parameters
    ----------
    log_evidence : torch.Tensor
        The log evidence of each unit (row) under each model, float64.
    alpha0 : torch.Tensor
        The prior Dirichlet counts.

    Returns
    -------
    RandomEffects
        The posterior, exceedance probabilities, and omnibus risk.

    Raises
    ------
    ExperimentError
        If the fixed-point scheme does not settle.
    """
    units, models = log_evidence.shape
    alpha = alpha0.clone()
    iterations = 0
    while True:
        iterations += 1
        expected_log = torch.digamma(alpha) - torch.digamma(alpha.sum())
        assignments = torch.softmax(log_evidence + expected_log, dim=1)
        updated = alpha0 + assignments.sum(dim=0)
        change = float((updated - alpha).abs().max())
        alpha = updated
        if change <= _VB_TOLERANCE:
            break
        if iterations >= _VB_ITERATIONS:
            raise ExperimentError(
                "experiment-evidence",
                "the random-effects fixed point did not settle in "
                f"{_VB_ITERATIONS} iterations",
            )
    expected_log = torch.digamma(alpha) - torch.digamma(alpha.sum())
    assignments = torch.softmax(log_evidence + expected_log, dim=1)
    # F1 = E[log p(y, m, r)] + H[q(m)] + H[q(r)]
    log_prior_dirichlet = (
        torch.lgamma(alpha0.sum())
        - torch.lgamma(alpha0).sum()
        + ((alpha0 - 1.0) * expected_log).sum()
    )
    expected_joint = (
        log_prior_dirichlet + (assignments * (log_evidence + expected_log)).sum()
    )
    assignment_entropy = -torch.special.xlogy(assignments, assignments).sum()
    dirichlet_entropy = (
        torch.lgamma(alpha).sum()
        - torch.lgamma(alpha.sum())
        - ((alpha - 1.0) * expected_log).sum()
    )
    free_energy = float(expected_joint + assignment_entropy + dirichlet_entropy)
    null_free_energy = float(
        (torch.logsumexp(log_evidence, dim=1) - math.log(models)).sum()
    )
    difference = free_energy - null_free_energy
    risk = 1.0 / (1.0 + math.exp(difference)) if difference < 700 else 0.0
    exceedance = exceedance_probabilities(alpha)
    protected = (1.0 - risk) * exceedance + risk / models
    del units
    return RandomEffects(
        alpha=tuple(alpha.tolist()),
        frequencies=tuple((alpha / alpha.sum()).tolist()),
        assignments=tuple(tuple(row) for row in assignments.tolist()),
        exceedance=tuple(exceedance.tolist()),
        protected_exceedance=tuple(protected.tolist()),
        omnibus_risk=risk,
        free_energy=free_energy,
        null_free_energy=null_free_energy,
        iterations=iterations,
    )


def _log_evidence(run: PointRun, estimator: str) -> float:
    """A point's log evidence under one estimator.

    Parameters
    ----------
    run : PointRun
        The point's run.
    estimator : str
        The estimator.

    Returns
    -------
    float
        The log evidence.

    Raises
    ------
    ExperimentError
        If the record holds no finite estimate.
    """
    record = run.record
    outputs = record.get("outputs") if isinstance(record, dict) else None
    evidence = outputs.get("evidence") if isinstance(outputs, dict) else None
    entry = evidence.get(estimator) if isinstance(evidence, dict) else None
    value = entry.get("log_evidence") if isinstance(entry, dict) else None
    if not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise ExperimentError(
            "experiment-evidence",
            f"point {run.point.hash} records no finite {estimator} evidence",
        )
    return float(value)


def _compare(
    plan: ExperimentPlan,
    item: PlannedEvidence,
    runs: Sequence[PointRun],
) -> tuple[EvidenceComparison, ...]:
    """The comparisons of one ``evidence`` clause.

    Parameters
    ----------
    plan : ExperimentPlan
        The plan.
    item : PlannedEvidence
        The clause, with a ``compare`` sweep.
    runs : Sequence[PointRun]
        One run per point of the plan.

    Returns
    -------
    tuple[EvidenceComparison, ...]
        One comparison per assignment of the other sweeps, in sweep order.

    Raises
    ------
    ExperimentError
        If a point lacks its estimate.
    """
    compare = cast(str, item.compare)
    groups: dict[tuple[tuple[str, str], ...], dict[tuple[str, str], PointRun]] = {}
    models: list[str] = []
    units: list[str] = []
    for run in runs:
        values = {value.name: value.value for value in run.point.sweep}
        model = values[compare]
        unit = values[item.units] if item.units is not None else "null"
        if model not in models:
            models.append(model)
        if unit not in units:
            units.append(unit)
        given = tuple(
            (name, value)
            for name, value in values.items()
            if name not in (compare, item.units)
        )
        groups.setdefault(given, {})[(unit, model)] = run
    prior = torch.tensor(item.prior, dtype=torch.float64) if item.prior else None
    comparisons: list[EvidenceComparison] = []
    for given, cells in groups.items():
        table = [[cells[(unit, model)] for model in models] for unit in units]
        log_evidence = torch.tensor(
            [[_log_evidence(run, item.estimator) for run in row] for row in table],
            dtype=torch.float64,
        )
        group = log_evidence.sum(dim=0)
        if item.units is None and prior is not None:
            log_prior = torch.log(prior / prior.sum())
        else:
            log_prior = torch.full((len(models),), -math.log(len(models)))
        posterior = torch.softmax(group + log_prior.to(torch.float64), dim=0)
        effects = None
        if item.units is not None:
            alpha0 = (
                prior
                if prior is not None
                else torch.ones(len(models), dtype=torch.float64)
            )
            effects = _random_effects(log_evidence, alpha0)
        points = tuple(tuple(run.point.hash for run in row) for row in table)
        comparisons.append(
            EvidenceComparison(
                estimator=item.estimator,
                compare=compare,
                models=tuple(models),
                units=item.units,
                unit_values=tuple(units) if item.units is not None else (),
                given=tuple(
                    PointValue(name=name, value=value) for name, value in given
                ),
                points=points,
                log_evidence=tuple(tuple(row) for row in log_evidence.tolist()),
                group_log_evidence=tuple(group.tolist()),
                log_bayes_factors=tuple((group - group[0]).tolist()),
                posterior=tuple(posterior.tolist()),
                random_effects=effects,
                hash=tagged_digest(
                    "evidence-comparison/v1",
                    cast(
                        CoreJson,
                        {
                            "experiment": plan.hash,
                            "estimator": item.estimator,
                            "options": [[o.name, o.value] for o in item.options],
                            "compare": compare,
                            "units": item.units,
                            "prior": list(item.prior),
                            "points": [list(row) for row in points],
                        },
                    ),
                ),
            )
        )
    return tuple(comparisons)


def compare_evidence(
    plan: ExperimentPlan, runs: Sequence[PointRun]
) -> tuple[EvidenceComparison, ...]:
    """Compare the models of every ``evidence`` clause with a ``compare`` sweep.

    Parameters
    ----------
    plan : ExperimentPlan
        The plan.
    runs : Sequence[PointRun]
        One run per point, as `run_experiment` returns them.

    Returns
    -------
    tuple[EvidenceComparison, ...]
        The comparisons, clause by clause.

    Raises
    ------
    ExperimentError
        With code ``experiment-evidence`` if the runs are not the plan's
        points, a point lacks its estimate, or the random-effects scheme
        does not settle.
    """
    if [run.point.hash for run in runs] != [point.hash for point in plan.points]:
        raise ExperimentError(
            "experiment-evidence",
            "a comparison reads one run of each of the plan's points, in order",
            file=plan.file,
            line=plan.line,
        )
    comparisons: list[EvidenceComparison] = []
    for item in plan.evidence:
        if item.compare is None:
            continue
        try:
            comparisons.extend(_compare(plan, item, runs))
        except ExperimentError as error:
            raise ExperimentError(
                "experiment-evidence",
                f"evidence {item.estimator}: {error.message}",
                file=plan.file,
                line=item.line,
                column=item.column,
            ) from error
    return tuple(comparisons)


__all__ = [
    "EvidenceComparison",
    "RandomEffects",
    "compare_evidence",
    "exceedance_probabilities",
]
