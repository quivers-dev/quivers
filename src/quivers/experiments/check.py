"""Checking an experiment's results against stored reference results.

An experiment may name a reference file (``reference "PATH" @blake3:...``)
and pin the tolerances of the comparison (``tolerance mean = 0.05, sd =
0.1``), as posteriordb stores reference posteriors to test inference
against. `check_experiment` compares every point's run with the reference's
point of the same swept values:

* for a fit, every site's posterior mean and standard deviation, elementwise:
  the fitted mean must lie within ``mean`` reference standard deviations of
  the reference mean, and the fitted standard deviation within ``sd`` times
  the reference standard deviation of it;
* for a run, the value, elementwise, within the absolute tolerance
  ``value``; a value that is not a number must be equal.

Every statistic compared needs a pinned tolerance, so a comparison never
falls back to a default. `write_reference` stores the current results as a
reference file and returns the pin to write.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

import didactic.api as dx

from quivers.dsl.ast_nodes.experiments import ExperimentDecl
from quivers.experiments._lockfile import resolve_pin, update_command
from quivers.experiments.data import check_pin, file_digest, render_pin
from quivers.experiments.errors import ExperimentError
from quivers.experiments.plan import ExperimentPlan, declared_experiments
from quivers.experiments.runner import PointRun
from quivers.qiec.serialization import JsonValue

REFERENCE_FORMAT = "qvr-experiment-reference/v1"
"""The format of a reference file."""

_STATISTICS: dict[str, tuple[str, ...]] = {
    "fit": ("mean", "sd"),
    "run": ("value",),
    "learn": ("value",),
}

type Statistic = Literal["mean", "sd", "value"]
"""A compared statistic."""


class Comparison(dx.Model):
    """One compared number.

    Parameters
    ----------
    site : str
        The site compared, or empty for a run's value.
    statistic : Statistic
        What is compared.
    position : tuple[int, ...]
        The element's position in the statistic's tensor.
    fitted : float | str
        The experiment's number (or a non-numeric value, as JSON).
    reference : float | str
        The reference's.
    bound : float
        The largest difference accepted.
    passed : bool
        Whether the difference is within the bound.
    """

    site: str
    statistic: Statistic
    position: tuple[int, ...]
    fitted: float | str
    reference: float | str
    bound: float
    passed: bool


class PointCheck(dx.Model):
    """The comparison of one point with the reference.

    Parameters
    ----------
    label : str
        The point's swept values.
    comparisons : tuple[Comparison, ...]
        Every compared number.
    """

    label: str
    comparisons: tuple[Comparison, ...]

    @property
    def passed(self) -> bool:
        """Whether every comparison passed.

        Returns
        -------
        bool
            True when none failed.
        """
        return all(item.passed for item in self.comparisons)


class CheckReport(dx.Model):
    """The comparison of an experiment with its reference.

    Parameters
    ----------
    experiment : str
        The experiment.
    reference : str
        The reference file.
    points : tuple[PointCheck, ...]
        One check per point.
    """

    experiment: str
    reference: str
    points: tuple[PointCheck, ...]

    @property
    def passed(self) -> bool:
        """Whether every point passed.

        Returns
        -------
        bool
            True when every comparison of every point passed.
        """
        return all(point.passed for point in self.points)


def _object(value: JsonValue, what: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise ExperimentError("experiment-reference", f"{what} is not an object")
    return value


def _point_values(record: JsonValue) -> dict[str, JsonValue]:
    point = _object(_object(record, "a record").get("point"), "a record's point")
    return _object(point.get("values"), "a record's point values")


def _results(record: JsonValue) -> dict[str, JsonValue]:
    """The statistics of a record that a reference stores."""
    outputs = _object(_object(record, "a record").get("outputs"), "a record's outputs")
    if outputs.get("kind") == "fit":
        summary = _object(outputs.get("summary"), "a fit's summary")
        return {
            "summary": {
                site: {
                    "mean": _object(item, "a site summary").get("mean"),
                    "sd": _object(item, "a site summary").get("sd"),
                }
                for site, item in summary.items()
            }
        }
    if outputs.get("kind") == "learn":
        return {"value": _object(outputs.get("metrics"), "learning metrics")}
    result = _object(outputs.get("result"), "a run's result")
    return {"value": result.get("value")}


def reference_data(plan: ExperimentPlan, runs: Sequence[PointRun]) -> JsonValue:
    """The reference file content of an experiment's current results.

    Parameters
    ----------
    plan : ExperimentPlan
        The experiment.
    runs : Sequence[PointRun]
        Its runs.

    Returns
    -------
    JsonValue
        The reference: one entry per point with its swept values and its
        posterior means and standard deviations (a fit) or value (a run).
    """
    return {
        "format": REFERENCE_FORMAT,
        "experiment": plan.name,
        "kind": plan.kind,
        "points": [
            {"values": _point_values(run.record), **_results(run.record)}
            for run in runs
        ],
    }


def write_reference(
    plan: ExperimentPlan, runs: Sequence[PointRun], path: str | Path
) -> str:
    """Store an experiment's current results as its reference file.

    Parameters
    ----------
    plan : ExperimentPlan
        The experiment.
    runs : Sequence[PointRun]
        Its runs.
    path : str | Path
        The reference file to write.

    Returns
    -------
    str
        The pin to write after the reference's path, ``@blake3:<digest>``.
    """
    data = (
        json.dumps(
            reference_data(plan, runs), indent=2, sort_keys=True, allow_nan=False
        )
        + "\n"
    ).encode("utf-8")
    Path(path).write_bytes(data)
    return render_pin(file_digest(data))


def _flatten(
    value: JsonValue, position: tuple[int, ...] = ()
) -> list[tuple[tuple[int, ...], JsonValue]]:
    if isinstance(value, list):
        items: list[tuple[tuple[int, ...], JsonValue]] = []
        for index, item in enumerate(value):
            items.extend(_flatten(item, (*position, index)))
        return items
    return [(position, value)]


def _number(value: JsonValue) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _tolerances(experiment: ExperimentDecl, kind: str, file: str) -> dict[str, float]:
    accepted = _STATISTICS[kind]
    tolerances: dict[str, float] = {}
    for item in experiment.tolerances:
        if item.name not in accepted:
            raise ExperimentError(
                "experiment-reference",
                f"a {kind} compares {', '.join(accepted)}; {item.name!r} is "
                "not one of them",
                file=file,
                line=item.line,
                column=item.col,
            )
        value = json.loads(item.value)
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            raise ExperimentError(
                "experiment-reference",
                f"tolerance {item.name} is a nonnegative number, not {item.value}",
                file=file,
                line=item.line,
                column=item.col,
            )
        tolerances[item.name] = float(value)
    missing = [name for name in accepted if name not in tolerances]
    if missing:
        raise ExperimentError(
            "experiment-reference",
            f"experiment {experiment.name} compares {', '.join(accepted)} and pins "
            f"no tolerance for {', '.join(missing)}; write `tolerance "
            + ", ".join(f"{name} = ..." for name in missing)
            + "`",
            file=file,
            line=experiment.line,
            column=experiment.col,
        )
    return tolerances


def _compare_values(
    site: str,
    statistic: Statistic,
    fitted: JsonValue,
    reference: JsonValue,
    bound: JsonValue,
    tolerance: float,
) -> list[Comparison]:
    fitted_items = _flatten(fitted)
    reference_items = _flatten(reference)
    bound_items = _flatten(bound) if isinstance(bound, list) else None
    if [p for p, _ in fitted_items] != [p for p, _ in reference_items]:
        raise ExperimentError(
            "experiment-reference",
            f"{statistic} of {site or 'the value'} has another shape in the reference",
        )
    comparisons: list[Comparison] = []
    for index, ((position, ours), (_, theirs)) in enumerate(
        zip(fitted_items, reference_items, strict=True)
    ):
        scale = 1.0
        if bound_items is not None:
            scale_value = _number(bound_items[index][1])
            scale = abs(scale_value) if scale_value is not None else math.inf
        elif isinstance(bound, int | float) and not isinstance(bound, bool):
            scale = abs(float(bound))
        left, right = _number(ours), _number(theirs)
        if left is None or right is None:
            comparisons.append(
                Comparison(
                    site=site,
                    statistic=statistic,
                    position=position,
                    fitted=json.dumps(ours),
                    reference=json.dumps(theirs),
                    bound=0.0,
                    passed=ours == theirs,
                )
            )
            continue
        limit = tolerance * scale
        comparisons.append(
            Comparison(
                site=site,
                statistic=statistic,
                position=position,
                fitted=left,
                reference=right,
                bound=limit,
                passed=abs(left - right) <= limit,
            )
        )
    return comparisons


def check_experiment(plan: ExperimentPlan, runs: Sequence[PointRun]) -> CheckReport:
    """Compare an experiment's runs with its pinned reference.

    Parameters
    ----------
    plan : ExperimentPlan
        The experiment.
    runs : Sequence[PointRun]
        Its runs, one per point.

    Returns
    -------
    CheckReport
        Every comparison, with whether it passed.

    Raises
    ------
    ExperimentError
        With code ``experiment-reference`` if the experiment names no
        reference, the reference is unpinned or its pin does not match, it
        is not a reference of this experiment's kind, it lacks a point, or
        a compared statistic has no pinned tolerance.
    """
    experiment = next(
        item for item in declared_experiments(plan.file) if item.name == plan.name
    )
    if experiment.reference is None:
        raise ExperimentError(
            "experiment-reference",
            f"experiment {plan.name} names no reference; add a "
            '`reference "PATH"` clause',
            file=plan.file,
            line=experiment.line,
            column=experiment.col,
        )
    clause = experiment.reference
    path = (Path(plan.file).resolve().parent / clause.path).resolve()
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ExperimentError(
            "experiment-reference",
            f"cannot read reference {clause.path}: {error.strerror or error}",
            file=plan.file,
            line=clause.line,
            column=clause.col,
        ) from error
    digest = file_digest(data)
    check_pin(
        path,
        resolve_pin(plan.file, plan.name, clause, locked=plan.locked, digest=digest),
        digest,
        origin=plan.file,
        line=clause.line,
        column=clause.col,
        remedy=None
        if clause.pin is not None
        else f"run {update_command(plan.file, plan.name)}",
    )
    tolerances = _tolerances(experiment, plan.kind, plan.file)
    reference = _object(cast(JsonValue, json.loads(data)), "the reference")
    if (
        reference.get("format") != REFERENCE_FORMAT
        or reference.get("kind") != plan.kind
    ):
        raise ExperimentError(
            "experiment-reference",
            f"{clause.path} is not a {plan.kind} reference ({REFERENCE_FORMAT})",
            file=plan.file,
            line=clause.line,
            column=clause.col,
        )
    stored = reference.get("points")
    if not isinstance(stored, list):
        raise ExperimentError("experiment-reference", f"{clause.path} has no points")
    checks: list[PointCheck] = []
    for run in runs:
        values = _point_values(run.record)
        match = next(
            (
                _object(item, "a reference point")
                for item in stored
                if _object(item, "a reference point").get("values") == values
            ),
            None,
        )
        if match is None:
            raise ExperimentError(
                "experiment-reference",
                f"{clause.path} has no point {run.point.label or '(the only point)'}",
                file=plan.file,
                line=clause.line,
                column=clause.col,
            )
        ours = _results(run.record)
        comparisons: list[Comparison] = []
        if plan.kind == "fit":
            fitted = _object(ours["summary"], "a fit's summary")
            expected = _object(match.get("summary"), "a reference summary")
            for site in sorted(expected):
                if site not in fitted:
                    raise ExperimentError(
                        "experiment-reference",
                        f"the reference has site {site!r} and the fit does not",
                    )
                mine = _object(fitted[site], "a site summary")
                theirs = _object(expected[site], "a reference site summary")
                comparisons.extend(
                    _compare_values(
                        site,
                        "mean",
                        mine["mean"],
                        theirs["mean"],
                        theirs["sd"],
                        tolerances["mean"],
                    )
                )
                comparisons.extend(
                    _compare_values(
                        site,
                        "sd",
                        mine["sd"],
                        theirs["sd"],
                        theirs["sd"],
                        tolerances["sd"],
                    )
                )
        elif plan.kind == "learn":
            metrics = _object(ours["value"], "learning metrics")
            expected = _object(match.get("value"), "reference learning metrics")
            if metrics.keys() != expected.keys():
                raise ExperimentError(
                    "experiment-reference", "learning metric names differ"
                )
            for name in sorted(metrics):
                comparisons.extend(
                    _compare_values(
                        name,
                        "value",
                        metrics[name],
                        expected[name],
                        1.0,
                        tolerances["value"],
                    )
                )
        else:
            comparisons.extend(
                _compare_values(
                    "",
                    "value",
                    ours["value"],
                    match.get("value"),
                    1.0,
                    tolerances["value"],
                )
            )
        checks.append(PointCheck(label=run.point.label, comparisons=tuple(comparisons)))
    return CheckReport(
        experiment=plan.name, reference=clause.path, points=tuple(checks)
    )


__all__ = [
    "CheckReport",
    "Comparison",
    "PointCheck",
    "REFERENCE_FORMAT",
    "Statistic",
    "check_experiment",
    "reference_data",
    "write_reference",
]
