"""The typed QVR boundary for finite learning plans."""

from __future__ import annotations

import didactic.api as dx

from quivers.experiments.errors import ExperimentError
from quivers.learning.plan import TrainingSpec
from quivers.learning.structured import check_plan
from quivers.qiec.entries import invoke_entry
from quivers.qiec.types import BOOL, INT, REAL, STRING, RecordType

__all__ = []

_FIELDS = {
    **dict.fromkeys(
        (
            "channel",
            "proofs",
            "interpretation",
            "observed",
            "free_edit",
            "objective",
            "initial",
            "reference",
        ),
        STRING,
    ),
    **dict.fromkeys(("target", "rejected"), BOOL),
    **dict.fromkeys(("edit_cost", "keep_mass", "rate", "beta", "clip"), REAL),
    **dict.fromkeys(("steps", "group_size", "epochs"), INT),
}


def validate_learning_entry(module, name):
    """Check the plan builder's carrier and effect row without invoking it."""
    definition = next((item for item in module.computations if item.name == name), None)
    if (
        definition is None
        or any(entry.name == name for entry in module.entries)
        or definition.telescope
        or definition.type.effects.entries
        or definition.type.effects.tail
    ):
        raise ValueError("infer learn requires a pure define without static arguments")
    result = definition.type.result
    if (
        not isinstance(result, RecordType)
        or result.row.tail is not None
        or {field.label: field.type for field in result.row.fields} != _FIELDS
    ):
        raise ValueError(
            "infer learn requires a define returning std.learning.TrainingPlan"
        )


def check_qvr_plan(plan, given, store, engine):
    """Evaluate the pure constructor, then use the shared Python checker."""
    try:
        definition = next(
            item for item in plan.module.computations if item.name == plan.entry
        )
        built = invoke_entry(
            plan.module,
            plan.entry,
            tuple(given[item.name] for item in definition.parameters),
            seed=plan.seed,
        ).to_data()["value"]
        spec = TrainingSpec(**built)
        return check_plan(plan.module, spec, seed=plan.seed, store=store, engine=engine)
    except (dx.ValidationError, ValueError, TypeError, KeyError) as error:
        raise ExperimentError(
            "experiment-learning", str(error), file=plan.file, line=plan.line
        ) from error
