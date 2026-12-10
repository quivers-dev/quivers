"""Every engine switch gives the same member results as the fixed-word evaluator.

Each case of the fixed-word query grid is run through the generated QVR
members with the engine off (the fixed-word observation graph), and with
the engine on under each combination of its switches: the wavefront on
and off, and each closure solver per component and over the whole plan.
"""

from __future__ import annotations

import pytest
import torch

from quivers.core.relations.engine import ClosureOptions, CompileOptions
from quivers.core.relations.engine.arcweight_backend import arcweight_module
from quivers.core.relations.engine.options import engine_options
from tests.qiec.test_text_relation_queries import _CASES, _best, _run

MEMBERS = ("weight", "log_prob", "counts", "arc_counts", "entropy")
"""The members whose values the fixed-word evaluator defines.

`best` follows the engine's documented tie rule, so its switches are
compared with each other and with lazy composition off; `sample` is
checked against the exact path law.
"""

SWITCHES = (
    {"wavefront": True},
    {"wavefront": False},
    {"wavefront": False, "closure": ClosureOptions(solver="dense")},
    {
        "wavefront": False,
        "closure": ClosureOptions(solver="iterative", tolerance=1e-15),
    },
    {"wavefront": False, "closure": ClosureOptions(per_component=False)},
    {"wavefront": False, "closure": ClosureOptions(exact_order=1, tolerance=1e-15)},
) + (({"wavefront": False, "backend": "arcweight"},) if arcweight_module() else ())

RELATIVE = 1e-9
"""Agreement of two evaluations; the iterative solve meets it at its tolerance."""


def _flat(value: object) -> list[float]:
    if isinstance(value, torch.Tensor):
        return [float(item) for item in value.detach().reshape(-1).tolist()]
    labels = getattr(value, "labels", None)
    if labels is not None:
        return [item for label in labels for item in _flat(value.field(label))]  # type: ignore[attr-defined]
    if isinstance(value, tuple):
        return [item for part in value for item in _flat(part)]
    return [float(value)]  # type: ignore[arg-type]


def _member_cases():
    for algebra in ("markov", "logprob"):
        for name, observed, _ in _CASES:
            for member in MEMBERS:
                if member == "arc_counts" and name not in ("edit", "step"):
                    continue
                yield algebra, name, member, observed


def _evaluate(algebra, name, member, observed):
    try:
        return _flat(_run(algebra, name, member, observed))
    except Exception as error:  # the same refusal on every path
        return type(error).__name__


@pytest.mark.parametrize("algebra,name,member,observed", list(_member_cases()))
def test_every_switch_agrees_with_the_fixed_word_evaluator(
    algebra, name, member, observed
):
    with engine_options(enabled=False):
        expected = _evaluate(algebra, name, member, observed)
    for switches in SWITCHES:
        with engine_options(**switches):
            actual = _evaluate(algebra, name, member, observed)
        if isinstance(expected, str):
            assert actual == expected, switches
            continue
        assert actual == pytest.approx(expected, rel=RELATIVE, abs=1e-12), switches


def _best_record(algebra, name, observed) -> tuple[float, list[float], tuple[str, ...]]:
    weight, counts, texts = _best(algebra, name, observed)
    return float(weight), counts.tolist(), texts


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
@pytest.mark.parametrize(
    "name,observed", [(name, observed) for name, observed, _ in _CASES]
)
def test_best_is_the_same_path_on_every_switch_and_route(algebra, name, observed):
    weight, counts, texts = _best_record(algebra, name, observed)
    routes = (*SWITCHES, {"compile": CompileOptions(lazy=False)})
    for switches in routes:
        with engine_options(**switches):
            other_weight, other_counts, other_texts = _best_record(
                algebra, name, observed
            )
        # the same path: equal counts and words, and its weight to rounding
        assert (other_counts, other_texts) == (counts, texts), switches
        assert other_weight == pytest.approx(weight, rel=RELATIVE), switches
