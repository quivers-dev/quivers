"""A member generated on demand, called from every place source holds a call.

The compiler generates a member such as ``J.check`` when a module names it.
A call may stand in a definition, a test, an experiment's binding or any
other part of a module that holds an expression, and the member is generated
for each of them.
"""

from __future__ import annotations

import inspect
import types
import typing
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import didactic.api as dx
import pytest

from quivers.dsl import ast_nodes as surface
from quivers.dsl import loads
from quivers.dsl.qiec_lowering import names_beside, qiec_projection, written_names
from quivers.experiments import plan_experiment, run_experiment
from quivers.qiec.entries import entry_points
from quivers.testing import run_module

from tests.experiments._support import at, store_of

PLANTED = "Planted.member"
CALLS = (surface.LetExprNode, surface.QiecComputation)

SYNTAX = """syntax Types
    sorts
        Type : object
    constructors
        Unit : Type
        Arr : Type, Type -> Type

syntax Terms extends Types
    sorts
        Term : object
    constructors
        Star : Term
        Pair : Term, Term -> Term

judgment Same(left : Type in, right : Type out)
    rule reflexive : |- Same(A, A)

judgment Ty(t : Term in, ty : Type out)
    rule star : Same(Unit, A) |- Ty(Star, A)
"""

SCOPED = """import std.data as D

syntax Lambda
    sorts
        Type : object
        Term : object
    constructors
        O : Type
        Arr : Type, Type -> Type
        Lam : Type, (x : Term).Term -> Term

judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out)
    rule variable : lookup(ctx, i, A) |- Ty(ctx, Term.var(i), A)
    rule abstraction : Ty((ctx, x : A), M[x], B) |- Ty(ctx, Lam(A, x. M[x]), Arr(A, B))
"""


def _outcomes(path: Path, source: str) -> dict[str, tuple[str, str]]:
    """Each test of a module with its status and message."""
    path.write_text(source, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    return {item.name: (item.status, item.message) for item in report.results}


def test_a_test_calls_a_member_no_definition_names(tmp_path: Path) -> None:
    source = f"""{SYNTAX}
test "derived" =
    expect Ty.check(Star, Unit)

test "refused" =
    expect not Ty.check(Star, Arr(Unit, Unit))

test "outside the rules" =
    expect not Ty.check(Pair(Star, Star), Unit)

test "false" =
    expect Ty.check(Star, Arr(Unit, Unit))
"""
    outcomes = _outcomes(tmp_path / "m.qvr", source)
    assert {name: status for name, (status, _) in outcomes.items()} == {
        "derived": "passed",
        "refused": "passed",
        "outside the rules": "passed",
        "false": "failed",
    }


def test_a_property_and_an_example_call_a_member(tmp_path: Path) -> None:
    """The two types without an arrow and the four with one, each equal to itself."""
    source = f"""{SYNTAX}
property "every type is the same as itself" [cases=20, seed=1, size=2] forall (a : Types.Type) =
    expect Same.check(a, a)
"""
    outcomes = _outcomes(tmp_path / "m.qvr", source)
    assert outcomes == {"every type is the same as itself": ("passed", "")}


def test_a_call_says_by_its_arguments_whether_it_states_the_context(
    tmp_path: Path,
) -> None:
    source = f"""{SCOPED}
test "closed" =
    expect Ty.check(Lam(O, Lambda.Term.var(0)), Arr(O, O))

test "in a context" =
    expect Ty.check(D.Cons(O, D.Nil), Lambda.Term.var(0), O)

test "at another type" =
    expect not Ty.check(D.Cons(O, D.Nil), Lambda.Term.var(0), Arr(O, O))

test "no variable without a context" =
    expect not Ty.check(Lambda.Term.var(0), O)
"""
    outcomes = _outcomes(tmp_path / "m.qvr", source)
    assert set(outcomes.values()) == {("passed", "")}
    assert len(outcomes) == 4


def test_a_test_reads_the_value_and_the_failure_of_a_query(tmp_path: Path) -> None:
    source = f"""import std.data as D
{SYNTAX}
test "one answer" =
    expect Ty.infer(Star) == Ty.infer(Star)

test "the type" =
    expect Ty.infer(Star) == Ty.infer(Pair(Star, Star))

test "two outcomes" =
    expect Ty.explain(Star, Unit) != Ty.explain(Pair(Star, Star), Unit)
"""
    outcomes = _outcomes(tmp_path / "m.qvr", source)
    assert outcomes["one answer"] == outcomes["two outcomes"] == ("passed", "")
    status, message = outcomes["the type"]
    assert status == "failed"
    assert "Ok(Unit)" in message and "Err(" in message


def test_a_test_lists_what_a_deduction_derives(tmp_path: Path) -> None:
    """From `x x` the chart holds `S` over each position and over both."""
    source = """import std.semiring

object Token : FinSet 1

deduction G[W = std.semiring.Counting] : Token -> Token [start=S]
    atoms span, S, x
    rule join : span(I, K, S), span(K, J, S) |- span(I, J, S)
    lexicon
        "x" : S = x

define whole(rows : G.WeightedItems) : Int !{} =
    case rows
        G.weighted_nil =>
            return 0
        G.weighted_cons(item, _, tail) =>
            let rest <- whole(tail)
            if item == G.span(0, 2, G.S) then
                return rest + 1
            else
                return rest

test "the closure holds the whole string once" =
    expect whole(G.closure[2](["x", "x"], G.weighted_nil)) == 1

test "and no whole string from one word" =
    expect whole(G.closure[1](["x"], G.weighted_nil)) == 0
"""
    outcomes = _outcomes(tmp_path / "m.qvr", source)
    assert set(outcomes.values()) == {("passed", "")}
    assert len(outcomes) == 2


def test_an_experiment_binds_a_member_no_definition_names(tmp_path: Path) -> None:
    path = tmp_path / "m.qvr"
    path.write_text(
        f"""{SYNTAX}
export define estimate(derived : Bool) : Real !{{}} =
    return select(derived, 1.0, 0.0)

experiment once
    program estimate
    let derived <- Ty.check(Star, Unit)
    infer sample
    seed 1
""",
        encoding="utf-8",
    )
    (run,) = run_experiment(plan_experiment(path), store=store_of(tmp_path))
    assert at(run.record, "outputs", "result", "value") == 1.0


def test_an_experiment_binds_a_query_in_a_context(tmp_path: Path) -> None:
    path = tmp_path / "m.qvr"
    path.write_text(
        f"""{SCOPED}
export define estimate(derived : Bool) : Real !{{}} =
    return select(derived, 1.0, 0.0)

experiment once
    program estimate
    let derived <- Ty.check(D.Cons(O, D.Nil), Lambda.Term.var(0), O)
    infer sample
    seed 1
""",
        encoding="utf-8",
    )
    (run,) = run_experiment(plan_experiment(path), store=store_of(tmp_path))
    assert at(run.record, "outputs", "result", "value") == 1.0


def test_a_member_no_one_names_is_not_generated() -> None:
    module = loads(SYNTAX).qiec
    assert module is not None
    assert not [
        point.name
        for point in entry_points(module)
        if point.name.split(".")[0] in {"Ty", "Same"}
    ]


type Form = type | types.GenericAlias | types.UnionType | None
"""An annotation of a syntax node's field."""

type Planted = dx.Model | str | int | float | bool | tuple[Planted, ...] | None
"""A value of a syntax node's field."""


def _variants(model: type[dx.Model]) -> tuple[type[dx.Model], ...]:
    """The concrete nodes a field typed by a node's class holds."""
    if issubclass(model, dx.TaggedUnion) and dx.TaggedUnion in model.__bases__:
        return tuple(model.__variants__.values())
    return (model,)


@cache
def _fields(model: type[dx.Model]) -> dict[str, Form]:
    """A node's fields and their annotations."""
    hints: dict[str, Form] = {}
    for part in reversed(model.__mro__):
        if issubclass(part, dx.Model) and part.__module__.startswith("quivers."):
            hints.update(inspect.get_annotations(part, eval_str=True))
    return {name: hints[name] for name in model.__field_specs__}


def _nodes_of(form: Form) -> Iterator[type[dx.Model]]:
    """The node classes an annotation mentions, before their variants."""
    if isinstance(form, typing.TypeAliasType):
        yield from _nodes_of(form.__value__)
    elif isinstance(form, type) and issubclass(form, dx.Model):
        yield form
    else:
        for part in typing.get_args(form):
            if part is not Ellipsis and not isinstance(part, str | int):
                yield from _nodes_of(part)


def _nodes_required(model: type[dx.Model]) -> int:
    """How many of the fields a node requires hold nodes themselves."""
    return sum(
        any(True for _ in _nodes_of(form))
        for name, form in _fields(model).items()
        if model.__field_specs__[name].is_required
    )


def _least(form: Form) -> Planted:
    """The smallest value of an annotation."""
    if isinstance(form, typing.TypeAliasType):
        return _least(form.__value__)
    if form in (str, int, float, bool):
        return form("x") if form is str else form(1)
    origin, parts = typing.get_origin(form), typing.get_args(form)
    if origin is typing.Literal:
        return parts[0]
    if origin is tuple:
        return () if parts[-1] is Ellipsis else tuple(_least(part) for part in parts)
    if origin in (types.UnionType, typing.Union):
        return None if type(None) in parts else _least(parts[0])
    if isinstance(form, type) and issubclass(form, dx.Model):
        return _node(min(_variants(form), key=_nodes_required), {})
    raise AssertionError(f"no least value of {form!r}")


def _node(model: type[dx.Model], given: dict[str, Planted]) -> dx.Model:
    """A node with the fields given and the least value of each it requires."""
    required = {
        name: _least(form)
        for name, form in _fields(model).items()
        if name not in given and model.__field_specs__[name].is_required
    }
    return model(**required, **given)


def _around(form: Form, value: dx.Model) -> Planted:
    """A value of an annotation that holds a node."""
    if isinstance(form, typing.TypeAliasType):
        return _around(form.__value__, value)
    if isinstance(form, type) and isinstance(value, form):
        return value
    origin, parts = typing.get_origin(form), typing.get_args(form)
    holding = [
        part
        for part in parts
        if any(isinstance(value, node) for node in _nodes_of(part))
    ]
    if origin is tuple and parts[-1] is Ellipsis:
        return (_around(parts[0], value),)
    if origin is tuple:
        return tuple(
            _around(part, value) if part is holding[0] else _least(part)
            for part in parts
        )
    return _around(holding[0], value)


def _paths() -> dict[
    tuple[type[dx.Model], str], tuple[tuple[type[dx.Model], str], ...]
]:
    """The shortest way from a module to each field that holds an expression."""
    found: dict[tuple[type[dx.Model], str], tuple[tuple[type[dx.Model], str], ...]] = {}
    seen: set[type[dx.Model]] = {surface.Module}
    level: list[tuple[type[dx.Model], tuple[tuple[type[dx.Model], str], ...]]] = [
        (surface.Module, ())
    ]
    while level:
        following = []
        for model, path in level:
            for name, form in _fields(model).items():
                for node in _nodes_of(form):
                    if node in CALLS:
                        found.setdefault((model, name), (*path, (model, name)))
                    for variant in _variants(node):
                        if variant not in seen:
                            seen.add(variant)
                            following.append((variant, (*path, (model, name))))
        level = following
    return found


SITES = _paths()


@pytest.mark.parametrize(
    "site", SITES, ids=lambda site: f"{site[0].__name__}.{site[1]}"
)
def test_a_call_is_collected_from_every_field_that_holds_an_expression(
    site: tuple[type[dx.Model], str],
) -> None:
    """The fields are read off the syntax tree's types, so a new one is a case here."""
    path = SITES[site]
    form = _fields(site[0])[site[1]]
    call: dx.Model = (
        surface.LetExprCall(func=PLANTED, args=())
        if surface.LetExprNode in _nodes_of(form)
        else surface.QiecCallComputation(callee=PLANTED)
    )
    for model, name in reversed(path):
        call = _node(model, {name: _around(_fields(model)[name], call)})
    assert isinstance(call, surface.Module)
    assert PLANTED in written_names(qiec_projection(call)) | names_beside(call)


def test_the_walk_reaches_the_places_a_reader_expects() -> None:
    names = {f"{model.__name__}.{field}" for model, field in SITES}
    assert {
        "QiecComputationDecl.body",
        "TestExpect.subject",
        "TestLet.value",
        "ExperimentBinding.rhs",
        "StaticAssertDecl.condition",
        "LawDecl.left",
    } <= names
