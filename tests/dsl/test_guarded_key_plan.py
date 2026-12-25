"""Grouped plans start at live item rows produced by the checked guard."""

from math import log

import torch

from quivers.dsl import loads as load_source
from quivers.qiec import (
    DeductionOutcomeGrouping,
    DeductionOutcomes,
    QiecModule,
    RuntimeConstructor,
    dumps,
    loads,
    run_program,
)
from quivers.qiec.contracts import NormalizedWeightRows, Outcome, check_complexity
from quivers.qiec.types import BOOL
from quivers.stochastic.planning import PlanRecord
from tests.dsl.test_guarded_lexical_plan import _source as guarded_source


KEY = """
define read_form(item : Forms.Item) : Forms.Item !{} =
    case item motive => Forms.Item
        Forms.span(left, right, category, meaning) =>
            return meaning
        Forms.Box(child) =>
            return item
        Forms.On =>
            return item
        Forms.Off =>
            return item
        Forms.A =>
            return item
        Forms.B =>
            return item
        Forms.S =>
            return item
        Forms.plain =>
            return item

"""


def _source(accepts_off):
    first_program = "program raw :"
    declarations, programs = guarded_source("item", accepts_off).split(first_program, 1)
    return (
        declarations.replace(
            "    lexicon",
            "    rule share : span(I, K, A, On), span(K, J, B, plain) "
            "|- span(I, J, B, plain)\n    lexicon",
        )
        + KEY
        + (first_program + programs)
        .replace('"item"', "read_form")
        .replace("-> Forms.Outcomes", "-> Forms.read_form.Outcomes")
    )


def test_guarded_item_pushforward_groups_distinct_items_before_normalizing():
    guard_versions = []
    group_plans = []
    for chosen in (0, 1):
        wire = dumps(load_source(_source(bool(chosen))).qiec)
        module = loads(wire)
        assert isinstance(module, QiecModule) and dumps(module) == wire
        (chart,) = [
            handler
            for handler in module.handlers
            if isinstance(handler.foreign, DeductionOutcomes)
        ]
        (group,) = [
            handler
            for handler in module.handlers
            if isinstance(handler.foreign, DeductionOutcomeGrouping)
        ]
        key = next(item for item in module.computations if item.name == "read_form")
        constructor_names = {item.id: item.name for item in module.constructors}
        logs = torch.tensor(
            (-0.33, -0.91, -0.4), dtype=torch.float64, requires_grad=True
        )
        plans = []
        for normalized in (False, True):
            result = run_program(
                module,
                "normalized" if normalized else "raw",
                data={"sentence": ("x", "y")},
                sites={},
                parameters={
                    f"Forms.lex.{i}": value for i, value in enumerate(logs.unbind())
                },
            )
            row = result.value
            masses = {}
            for _ in range(2):
                assert (
                    isinstance(row, RuntimeConstructor)
                    and row.constructor == group.foreign.entry
                )
                meaning, weight, row = row.fields
                name = constructor_names[meaning.constructor]
                assert name not in masses
                masses[name] = weight
            assert (
                isinstance(row, RuntimeConstructor)
                and row.constructor == group.foreign.empty
            )
            actual = torch.stack((masses["Forms.plain"], masses["Forms.On"]))

            # Two guarded proofs give category S and form plain. The third
            # lexical occurrence gives category B in two separate applications,
            # one with form plain and one with form On.
            selected, other = logs[chosen] + log(2), logs[2]
            total = torch.logaddexp(selected, other)
            expected = torch.stack((total, other))
            gradient = logs.new_zeros((2, 3))
            p = (selected.detach() - total.detach()).exp()
            gradient[0, chosen], gradient[0, 2], gradient[1, 2] = p, 1 - p, 1
            if normalized:
                gradient = gradient - expected.detach().softmax(0) @ gradient
                expected = expected - expected.logsumexp(0)
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(
                torch.stack(
                    tuple(
                        torch.autograd.grad(value, logs, retain_graph=True)[0]
                        for value in actual
                    )
                ),
                gradient,
                atol=1e-12,
                rtol=1e-12,
            )

            packed, guarded, grouped, key_plan = (
                event
                for event in result.result.trace
                if event.event
                in {
                    "deduction.outcomes",
                    "deduction.outcomes.plan",
                    "deduction.grouped_outcomes",
                    "deduction.grouped_outcomes.plan",
                }
            )
            assert (
                packed.event == "deduction.outcomes"
                and guarded.event == "deduction.outcomes.plan"
            )
            assert (
                grouped.event == "deduction.grouped_outcomes"
                and key_plan.event == "deduction.grouped_outcomes.plan"
            )
            assert (
                guarded.detail["selector"] == "item"
                and guarded.detail["normalized"] is False
            )
            assert (
                guarded.detail["checked_rule_guards"]
                == packed.detail["checked_rule_guards"]
                == 6
            )
            assert grouped.detail["input_rows"] == packed.detail["positive_rows"] == 3
            assert (
                grouped.detail["distinct_keys"] == grouped.detail["positive_rows"] == 2
            )
            assert (
                grouped.detail["normalized"]
                is key_plan.detail["normalized"]
                is normalized
            )
            assert "checked_rule_guards" not in key_plan.detail
            assert key_plan.detail["key"] == str(key.id) and key_plan.detail[
                "handler"
            ] == str(group.id)
            (_, guards) = loads(guarded.detail["guard_bindings"])
            assert guards == chart.foreign.presentation.conditions
            plan = loads(key_plan.detail["plan"])
            assert (
                isinstance(plan, PlanRecord) and dumps(plan) == key_plan.detail["plan"]
            )
            assert plan.query.presentation == chart.foreign.presentation.id
            assert plan.query.input_types == (chart.output_type, BOOL)
            source = Outcome(key=key.id)
            assert plan.query.observable == (
                NormalizedWeightRows(source=source) if normalized else source
            )
            assert any(
                "starts at supplied item rows" in premise
                for premise in plan.assumptions
            )
            check_complexity(plan.complexity)
            plans.append(key_plan.detail["plan"])

        (guard,) = chart.foreign.presentation.conditions
        guard_versions.append(guard)
        group_plans.append(plans)
    before, after = guard_versions
    assert (
        before.id == after.id
        and before.type == after.type
        and before.body != after.body
    )
    assert group_plans[0] == group_plans[1]
