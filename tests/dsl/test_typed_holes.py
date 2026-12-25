"""Typed holes from source: checking, goals, runs around holes, export refusals.

A module with holes checks: each hole is well typed at its goal, which its
annotation or (bidirectionally) its position fixes, and every goal is
reported with the bindings in scope. The reference machine runs the module
around its holes. Every path that leaves the reference machine refuses the
module and lists every hole.
"""

from __future__ import annotations

from argparse import Namespace
import json
import pickle
from pathlib import Path

import pytest
import torch

from quivers._values import HeldValue

from quivers.cli import check as check_command
from quivers.cli.check import check_file
from quivers.cli.run import main as run_main
from quivers.dsl import CompileError, ParseError, load, loads, parse
from quivers.dsl.loading import check_module_language
from quivers.dsl.modules import FlatProgram, MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import _lower_qvr_with_companions, lower_qvr_to_qiec
from quivers.modeling import Model, VariationalMethod
from quivers.qiec import ExecutionFailure, invoke_entry, run_named
from quivers.qiec.evaluator import Indeterminate
from quivers.qiec.execution import resume_run
from quivers.qiec.goals import hole_goals, type_hole_names
from quivers.qiec.module import QiecModule
from quivers.qiec.holes import HoleError, hole_sites, refuse_holes
from quivers.qiec.serialization import SerializationError, dumps
from quivers.qiec.terms import (
    HoleValue,
    LiteralValue,
    Local,
    PrimitiveApplication,
    Return,
    Var,
)
from quivers.qiec.types import BOOL, INT, REAL, render_static
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

HOLED = """\
family Light : Type
    constructor Red : Light
    constructor Green : Light

define pick(b : Bool, x : Int) : Int !{} =
    if b then
        return x
    else
        return ?fallback

define scaled(x : Real) : Real !{} =
    let y = ?factor : Real
    return x * y

define project(p : ?P) : ?P !{} =
    return ?todo

?helper(n : Int) : Int

define use(n : Int) : Int !{} =
    let m <- helper(n)
    return m + 1

define light() : Light !{} =
    return ?colour
"""
"""Value holes at annotated and expected goals, a type hole, and a
declaration hole that another computation calls."""

COMPLETE = """\
define pick(b : Bool, x : Int) : Int !{} =
    if b then
        return x
    else
        return 0
"""
"""The hand-written encoding of ``pick`` with its unused branch written."""


def _module(source: str = HOLED):
    return lower_qvr_to_qiec(parse(source), module_name="holed", file_path="holed.qvr")


def _int(value: HeldValue) -> int:
    assert isinstance(value, torch.Tensor)
    return int(value)


def _open(value: HeldValue) -> Indeterminate:
    assert isinstance(value, Indeterminate)
    return value


def _goal(name: str):
    return next(goal for goal in hole_goals(_module()) if goal.name == name)


# -- checking and goals -----------------------------------------------------


def test_a_module_with_holes_checks_and_reports_every_goal() -> None:
    goals = {goal.name: goal for goal in hole_goals(_module())}
    assert set(goals) == {"fallback", "factor", "todo", "helper", "colour"}
    rendered = {name: goal.render() for name, goal in goals.items()}
    assert rendered["fallback"] == "?fallback : Int  [b : Bool, x : Int]"
    assert rendered["factor"] == "?factor : Real  [x : Real]"
    assert rendered["todo"] == "?todo : ?P  [p : ?P]"
    assert rendered["helper"] == "?helper : Int  [n : Int]"
    assert rendered["colour"] == "?colour : Light"
    assert goals["fallback"].declaration == "pick"
    assert (goals["fallback"].origin.line, goals["fallback"].origin.column) == (9, 15)
    assert type_hole_names(_module()) == ("P",)


def test_a_goal_comes_from_the_annotation_or_from_the_position() -> None:
    assert _goal("factor").type == REAL
    assert _goal("fallback").type == INT
    assert render_static(_goal("colour").type) == "Light"


def test_goal_equality_and_pickle_keep_the_checking_context() -> None:
    goal = _goal("fallback")
    same = pickle.loads(pickle.dumps(goal))
    extended = goal.with_(context=goal.context.extend(Local(name="extra", type=BOOL)))

    assert goal == same
    assert hash(goal) == hash(same)
    assert goal.context == same.context
    assert goal.render() == same.render()
    assert goal != extended


def test_a_hole_whose_position_fixes_no_goal_is_refused() -> None:
    source = "define f(x : Int) : Int !{} =\n    let y = ?h\n    return x\n"
    with pytest.raises(QiecDiagnosticError) as raised:
        _module(source)
    assert raised.value.code == "qiec-hole-goal"
    assert "?h : T" in str(raised.value)


def test_an_annotation_that_contradicts_the_position_is_refused() -> None:
    source = "define f(x : Int) : Int !{} =\n    return ?h : Bool\n"
    with pytest.raises(QiecDiagnosticError) as raised:
        _module(source)
    assert raised.value.code == "qiec-hole-goal"
    assert "annotated Bool" in str(raised.value)
    assert "expects Int" in str(raised.value)


def test_a_hole_is_well_typed_at_its_goal_and_at_no_other() -> None:
    source = "define f(x : Int) : Bool !{} =\n    let y = ?h : Int\n    return y\n"
    with pytest.raises(QiecDiagnosticError) as raised:
        _module(source)
    assert "Int" in str(raised.value) and "Bool" in str(raised.value)


def test_a_type_hole_is_an_unknown_type_distinct_from_every_other() -> None:
    parametric = "define keep(x : ?A) : ?A !{} =\n    return x\n"
    assert type_hole_names(_module(parametric)) == ("A",)
    concrete = "define bump(x : ?A) : Int !{} =\n    return x + 1\n"
    with pytest.raises(QiecDiagnosticError) as raised:
        _module(concrete)
    assert "?A" in str(raised.value)


def test_a_qualified_hole_name_is_refused() -> None:
    with pytest.raises(ParseError, match="hole name 'a.b' is qualified"):
        parse("define f(x : Int) : Int !{} =\n    return ?a.b\n")


def test_qvr_check_reports_each_hole_as_a_note_and_passes(tmp_path: Path) -> None:
    path = tmp_path / "holed.qvr"
    path.write_text(HOLED)
    diagnostics = check_file(path)
    assert all(d.severity == "note" and d.code == "qiec-hole" for d in diagnostics)
    messages = [d.message for d in diagnostics]
    assert messages[0] == "type hole ?P : Type"
    assert "goal ?fallback : Int  [b : Bool, x : Int] in pick" in messages
    assert "goal ?helper : Int  [n : Int] in helper" in messages
    assert len(diagnostics) == 6


def test_holes_of_an_imported_module_are_named_by_their_module() -> None:
    library = "export define fill(x : Int) : Int !{} =\n    return ?gap\n"
    root = "import lib\n\ndefine top(x : Int) : Int !{} =\n    return ?gap\n"
    flat = interpret_source(root, loader=MappingLoader({"lib": library}))
    module = _lower_qvr_with_companions(flat.module, module_name="root").module
    assert sorted(goal.name for goal in hole_goals(module)) == ["gap", "lib:gap"]


def test_a_declaration_hole_in_a_nested_or_dotted_module_is_checked() -> None:
    hole = "?gap(x : Int) : Int\n"
    nested = "module N\n    " + hole
    library = MappingLoader({"tools.lib": hole})
    for source, expected in (
        (nested, "main.N:gap"),
        ("import tools.lib\n", "tools.lib:gap"),
    ):
        flat = interpret_source(source, loader=library)
        module = _lower_qvr_with_companions(flat.module, module_name="root").module
        assert [goal.name for goal in hole_goals(module)] == [expected]


# -- the reference machine ----------------------------------------------------


def test_an_unused_branch_holding_a_hole_runs_to_the_correct_value() -> None:
    holed = run_named(_module(), "pick", (True, 3))
    written = run_named(_module(COMPLETE), "pick", (True, 3))
    assert not holed.indeterminate
    assert _int(holed.value) == _int(written.value) == 3


def test_a_run_that_returns_a_hole_is_indeterminate_and_fills_settle_it() -> None:
    result = run_named(_module(), "pick", (False, 3))
    assert result.indeterminate
    assert isinstance(result.value, Indeterminate)
    assert _open(result.value).holes() == ("fallback",)
    assert result.to_data()["value"] == {
        "indeterminate": {
            "holes": ["?fallback"],
            "needed": None,
            "value": {"hole": "?fallback", "type": "Int"},
        }
    }
    filled = resume_run(result, {"fallback": Var(local=Local(name="x", type=INT))})
    assert not filled.indeterminate
    assert _int(filled.value) == 3


def test_a_needed_hole_suspends_the_run_and_a_fill_resumes_it() -> None:
    result = run_named(_module(), "use", (4,))
    assert result.indeterminate
    needed = _open(result.value).needed
    assert needed is not None
    assert needed.hole.name == "helper"
    assert _open(result.value).suspension is not None
    resumed = resume_run(result, {"helper": LiteralValue(value=10, type=INT)})
    assert _int(resumed.value) == 11


def test_resuming_replays_only_the_suspended_step() -> None:
    source = (
        "define tick(n : Int) : Int !{} =\n"
        "    return n + 1\n"
        "\n"
        "define staged(n : Int) : Int !{} =\n"
        "    let a <- tick(n)\n"
        "    let b = ?later : Int\n"
        "    return a + b\n"
    )
    result = run_named(_module(source), "staged", (1,))
    calls_before = [event for event in result.trace if event.event == "call.entered"]
    resumed = resume_run(result, {"later": LiteralValue(value=5, type=INT)})
    calls_after = [event for event in resumed.trace if event.event == "call.entered"]
    assert _int(resumed.value) == 7
    assert len(calls_after) == len(calls_before)


def test_a_fill_may_hold_holes_of_its_own() -> None:
    source = (
        "define twice(n : Int) : Int !{} =\n"
        "    let a = ?first : Int\n"
        "    return a * 2\n"
    )
    module = _module(source)
    result = run_named(module, "twice", (1,))
    assert _open(result.value).holes() == ("first",)
    needed = _open(result.value).needed
    assert needed is not None
    inner = HoleValue(name="second", type=INT, origin=needed.hole.origin)
    partial = resume_run(result, {"first": inner})
    assert partial.indeterminate
    assert _open(partial.value).holes() == ("second",)
    done = resume_run(partial, {"second": Var(local=Local(name="n", type=INT))})
    assert _int(done.value) == 2


def test_a_suspension_resumes_once() -> None:
    result = run_named(_module(), "use", (4,))
    resume_run(result, {"helper": LiteralValue(value=1, type=INT)})
    with pytest.raises(ExecutionFailure) as raised:
        resume_run(result, {"helper": LiteralValue(value=2, type=INT)})
    assert raised.value.diagnostic.code == "qiec-run-evaluation"
    assert "resumes once" in raised.value.diagnostic.message


def test_a_fill_of_the_wrong_type_is_refused() -> None:
    result = run_named(_module(), "pick", (False, 3))
    with pytest.raises(ExecutionFailure) as raised:
        resume_run(result, {"fallback": LiteralValue(value=True, type=BOOL)})
    assert raised.value.diagnostic.code == "qiec-hole-fill"
    assert (
        "has type Bool, but the hole's goal is Int" in raised.value.diagnostic.message
    )


def test_a_fill_of_a_binding_the_hole_cannot_see_is_refused() -> None:
    result = run_named(_module(), "pick", (False, 3))
    with pytest.raises(ExecutionFailure) as raised:
        resume_run(result, {"fallback": Var(local=Local(name="n", type=INT))})
    assert raised.value.diagnostic.code == "qiec-hole-fill"


def test_a_fill_of_no_hole_is_refused() -> None:
    result = run_named(_module(), "pick", (False, 3))
    with pytest.raises(ExecutionFailure) as raised:
        resume_run(result, {"nothing": LiteralValue(value=1, type=INT)})
    assert raised.value.diagnostic.code == "qiec-hole-fill"
    assert "has no hole ?nothing" in raised.value.diagnostic.message


def test_a_determinate_run_has_nothing_to_resume() -> None:
    result = run_named(_module(), "pick", (True, 3))
    with pytest.raises(ExecutionFailure) as raised:
        resume_run(result, {})
    assert raised.value.diagnostic.code == "qiec-run-resume"


def test_a_filled_declaration_hole_agrees_with_its_written_definition() -> None:
    written = _module(
        "define helper(n : Int) : Int !{} =\n"
        "    return n * 3\n"
        "\n"
        "define use(n : Int) : Int !{} =\n"
        "    let m <- helper(n)\n"
        "    return m + 1\n"
    )
    expected = run_named(written, "use", (5,))
    body = next(c for c in written.computations if c.name == "helper").body
    assert isinstance(body, Return)
    product = body.value
    assert isinstance(product, PrimitiveApplication)
    holed = run_named(_module(), "use", (5,))
    filled = resume_run(holed, {"helper": product})
    assert _int(filled.value) == _int(expected.value) == 16


# -- export paths -------------------------------------------------------------

EVERY_HOLE = (
    "?P : Type",
    "?fallback : Int",
    "?factor : Real",
    "?todo : ?P",
    "?helper : Int",
    "?colour : Light",
)


def _lists_every_hole(message: str) -> None:
    for hole in EVERY_HOLE:
        assert hole in message, f"{hole} missing from: {message}"


def test_hole_sites_list_every_hole_with_its_position() -> None:
    sites = hole_sites(_module())
    assert [site.render().split(" at ")[0] for site in sites] == list(EVERY_HOLE)
    assert sites[1].render() == "?fallback : Int at holed.qvr:9:15"


def test_hole_site_equality_and_pickle_keep_the_origin() -> None:
    site = hole_sites(_module())[1]
    assert site.origin is not None
    same = pickle.loads(pickle.dumps(site))
    moved = site.with_(origin=site.origin.with_(line=10))

    assert site == same
    assert hash(site) == hash(same)
    assert site.render() == same.render()
    assert moved.render() == "?fallback : Int at holed.qvr:10:15"
    assert site != moved


def test_the_export_hook_refuses_and_lists_every_hole() -> None:
    with pytest.raises(HoleError) as raised:
        refuse_holes(_module(), action="an experiment run")
    assert raised.value.code == "qiec-hole"
    assert str(raised.value).startswith("an experiment run needs a complete module")
    _lists_every_hole(str(raised.value))
    refuse_holes(_module(COMPLETE), action="an experiment run")


def test_serialization_refuses_a_module_with_holes() -> None:
    with pytest.raises(SerializationError) as raised:
        dumps(_module())
    _lists_every_hole(str(raised.value))
    assert dumps(_module(COMPLETE))


def test_compilation_to_pytorch_refuses_a_module_with_holes() -> None:
    with pytest.raises(CompileError) as raised:
        loads(HOLED)
    assert "compilation to PyTorch needs a complete module" in str(raised.value)
    _lists_every_hole(str(raised.value))
    assert raised.value.line == 9
    loads(COMPLETE)


HOLED_PROGRAM = """\
object Row : FinSet _
object Out : Real 1
define shift(b : Real) : Real !{} =
    return ?offset : Real
program regression(x : Real[Fin Row], y : Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = b * x
    observe y : Row <- Normal(loc=mu, scale=1.0)
    return b
export regression
"""
"""A model whose program is complete, beside a computation with a hole."""


@pytest.mark.parametrize("target", available_targets())
def test_every_transpile_target_refuses_a_module_with_holes(target: str) -> None:
    with pytest.raises(UnsupportedConstruct) as raised:
        transpile(parse(HOLED_PROGRAM), target=target)
    assert raised.value.kinds == ["hole:offset: ?offset : Real at <source>:4:11"]
    assert "the typed hole `?offset`" in str(raised.value)


def test_fitting_refuses_a_model_with_holes() -> None:
    data = {"x": torch.tensor([0.5, -1.0]), "y": torch.tensor([0.25, 0.5])}
    with pytest.raises(HoleError) as raised:
        Model(HOLED_PROGRAM).fit(data, method=VariationalMethod(num_steps=0, seed=0))
    assert str(raised.value).startswith("fitting needs a complete module")
    assert "?offset : Real" in str(raised.value)


def test_a_program_run_refuses_a_module_with_holes() -> None:
    module = _module(HOLED_PROGRAM)
    with pytest.raises(ExecutionFailure) as raised:
        invoke_entry(module, "regression", data={"x": 0.5, "y": 0.25})
    assert raised.value.diagnostic.code == "qiec-hole"
    assert "?offset : Real" in raised.value.diagnostic.message


def _run_args(path: Path, **overrides: object) -> Namespace:
    values: dict[str, object] = {
        "file": str(path),
        "computation": None,
        "arguments": [],
        "list": False,
        "static": [],
        "data": [],
        "site": [],
        "seed": None,
        "runtime": None,
        "fuel": None,
        "trace": False,
        "json": True,
        "holes": False,
        "cache": False,
    }
    values.update(overrides)
    return Namespace(**values)


def test_qvr_run_refuses_a_module_with_holes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "holed.qvr"
    path.write_text(HOLED)
    status = run_main(_run_args(path, computation="pick", arguments=["true", "3"]))
    payload = json.loads(capsys.readouterr().out)
    assert status == 1
    assert payload["diagnostics"][0]["code"] == "qiec-hole"
    _lists_every_hole(payload["diagnostics"][0]["message"])
    assert "--holes" in payload["diagnostics"][0]["message"]


def test_qvr_run_with_holes_runs_around_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "holed.qvr"
    path.write_text(HOLED)
    assert (
        run_main(
            _run_args(path, computation="pick", arguments=["true", "3"], holes=True)
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["value"] == 3
    assert (
        run_main(_run_args(path, computation="use", arguments=["4"], holes=True)) == 0
    )
    value = json.loads(capsys.readouterr().out)["value"]
    assert value == {
        "indeterminate": {"holes": ["?helper"], "needed": "?helper", "value": None}
    }


def test_qvr_run_with_holes_shows_an_indeterminate_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "holed.qvr"
    path.write_text(HOLED)
    run_main(
        _run_args(
            path, computation="pick", arguments=["false", "3"], holes=True, json=False
        )
    )
    assert (
        capsys.readouterr().out.strip()
        == "pick = indeterminate, holding ?fallback : Int"
    )


def test_qvr_run_will_not_cache_a_run_around_holes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "holed.qvr"
    path.write_text(HOLED)
    status = run_main(
        _run_args(
            path,
            computation="pick",
            arguments=["true", "3"],
            holes=True,
            cache=True,
            seed=0,
        )
    )
    payload = json.loads(capsys.readouterr().out)
    assert status == 1
    assert payload["diagnostics"][0]["code"] == "qiec-run-config"


GENERIC = """\
signature WorldModel
    family World : Type
    define pick(n : Int) : World !{}
    define holds(n : Int, w : World) : Bool !{}

module Discourse(W : WorldModel)
    export define truth(n : Int) : Bool !{} =
        let w <- W.pick(n)
        let h <- W.holds(n, w)
        if h then
            return true
        else
            return ?otherwise

    export define world(n : Int) : W.World !{} =
        return ?chosen
"""
"""A functor never applied, whose body has holes at a concrete and at an
abstract goal."""


def test_a_functor_with_an_unfilled_parameter_checks_around_its_holes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "generic.qvr"
    path.write_text(GENERIC)
    diagnostics = check_file(path)
    assert all(d.severity == "note" and d.code == "qiec-hole" for d in diagnostics)
    messages = [d.message for d in diagnostics]
    assert messages == [
        "goal ?generic.Discourse:otherwise : Bool  "
        "[n : Int, w : generic.Discourse#W:World, h : Bool] "
        "in generic.Discourse:truth",
        "goal ?generic.Discourse:chosen : generic.Discourse#W:World  [n : Int] "
        "in generic.Discourse:world",
    ]
    assert [(d.line, d.col) for d in diagnostics] == [(13, 19), (16, 15)]


def test_check_checks_the_checking_program_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The holes of generic code come from the one check of the checking
    program, which lowers every dependency, rather than a second check."""
    calls: list[str] = []

    def counted(
        flat: FlatProgram, *, module_name: str, file_path: str
    ) -> QiecModule | None:
        calls.append(module_name)
        return check_module_language(flat, module_name=module_name, file_path=file_path)

    monkeypatch.setattr(check_command, "check_module_language", counted)
    path = tmp_path / "generic.qvr"
    path.write_text(GENERIC)
    diagnostics = check_command.check_file(path)
    assert calls == ["generic"]
    assert [d.code for d in diagnostics] == ["qiec-hole", "qiec-hole"]


def test_a_functor_body_with_holes_is_refused_at_compilation(tmp_path: Path) -> None:
    path = tmp_path / "generic.qvr"
    path.write_text(GENERIC)
    with pytest.raises(CompileError) as raised:
        load(path)
    message = str(raised.value)
    assert message.startswith("compilation to PyTorch needs a complete module")
    assert "?generic.Discourse:otherwise : Bool" in message
    assert "?generic.Discourse:chosen : generic.Discourse#W:World" in message
