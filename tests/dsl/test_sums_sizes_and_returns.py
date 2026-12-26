"""The reader and the emitter for sums, size terms, arities, object spaces and returns.

Each form is read into the tree stated, and emitting a parse and parsing the
result gives the same tree (positions aside), emitting that again gives the
same text. A size is refused where a type is expected outside a static
argument, at its location.
"""

from __future__ import annotations

import json
import typing

import didactic.api as dx
import pytest

from quivers.dsl import parse
from quivers.dsl._grammar_introspection import (
    CONTINUOUS_CONSTRUCTORS,
    DISCRETE_CONSTRUCTORS,
)
from quivers.dsl.ast_nodes import (
    LetExprBinOp,
    Module,
    ProgramDecl,
    QiecComputationDecl,
    QiecEffectDecl,
    QiecFamilyDecl,
    QiecFinType,
    QiecIndexApplication,
    QiecIndexLiteral,
    QiecIndexName,
    QiecProductType,
    QiecSumType,
    QiecTypeApplication,
    QiecTypeName,
    ObjectDecl,
    TypeFromExpr,
)
from quivers.dsl.ast_nodes.declarations import RETURNED_VALUE
from quivers.dsl.ast_nodes.objects import ContinuousConstructor, DiscreteConstructor
from quivers.dsl.ast_nodes.program_steps import LetStep, SampleStep
from quivers.dsl.ast_nodes.qiec import (
    QiecBindComputation,
    QiecCallComputation,
    QiecCaseComputation,
    QiecConstructorPattern,
    QiecConstructorValue,
    QiecFunctionType,
    QiecModuleAlphabetSharing,
    QiecModuleSharing,
    QiecPureBinding,
)
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import ParseError


type _Json = str | int | float | bool | None | list[_Json] | dict[str, _Json]
"""A decoded JSON value."""


def _tree(source: str) -> dict[str, _Json]:
    """A parse with positions dropped, for comparing trees."""

    def strip(value: _Json) -> _Json:
        if isinstance(value, dict):
            return {
                key: strip(item)
                for key, item in value.items()
                if key not in ("line", "col")
            }
        if isinstance(value, list):
            return [strip(item) for item in value]
        return value

    loaded = json.loads(parse(source).model_dump_json())
    assert isinstance(loaded, dict)
    stripped = strip(loaded)
    assert isinstance(stripped, dict)
    return stripped


def _computation(module: Module) -> QiecComputationDecl:
    (statement,) = module.statements
    assert isinstance(statement, QiecComputationDecl)
    return statement


def _program(module: Module) -> ProgramDecl:
    (statement,) = module.statements
    assert isinstance(statement, ProgramDecl)
    return statement


def _name(name: str) -> QiecTypeName:
    return QiecTypeName(name=name)


def _plain(node: dx.Model) -> object:
    """A node with positions dropped, for comparing with a literal tree."""
    loaded = json.loads(node.model_dump_json())

    def strip(value: object) -> object:
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in ("line", "col")}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return strip(loaded)


def _types(source: str) -> list[object]:
    decl = _computation(parse(source))
    return [_plain(parameter.type_expr) for parameter in decl.parameters]


def test_product_binds_tighter_than_sum_and_sum_tighter_than_arrow() -> None:
    source = "define f(w : A + B * C) : A * B + C -> D !{} =\n    return g\n"
    decl = _computation(parse(source))
    (w,) = decl.parameters
    assert _plain(w.type_expr) == _plain(
        QiecSumType(
            summands=(_name("A"), QiecProductType(components=(_name("B"), _name("C"))))
        )
    )
    assert isinstance(decl.result_type, QiecFunctionType)
    assert _plain(decl.result_type.parameter) == _plain(
        QiecSumType(
            summands=(QiecProductType(components=(_name("A"), _name("B"))), _name("C"))
        )
    )


def test_an_unparenthesized_chain_is_flat_and_a_parenthesized_operand_is_one() -> None:
    flat, left, right, sums = _types(
        "define f(x : A * B * C, y : (A * B) * C, z : A * (B * C), s : (A + B) + C) : Int !{} =\n"
        "    return 0\n"
    )
    pair = QiecProductType(components=(_name("A"), _name("B")))
    assert flat == _plain(
        QiecProductType(components=(_name("A"), _name("B"), _name("C")))
    )
    assert left == _plain(QiecProductType(components=(pair, _name("C"))))
    assert right == _plain(
        QiecProductType(
            components=(
                _name("A"),
                QiecProductType(components=(_name("B"), _name("C"))),
            )
        )
    )
    assert sums == _plain(
        QiecSumType(
            summands=(QiecSumType(summands=(_name("A"), _name("B"))), _name("C"))
        )
    )


def test_infix_size_terms_read_as_nat_add_and_nat_mul() -> None:
    vec, fin = _types(
        "define f(v : Vec[A](n + 1), w : Real[Fin (2 * n + 1)]) : Real !{} =\n"
        "    return 0.0\n"
    )
    assert vec == _plain(
        QiecTypeApplication(
            constructor="Vec",
            static_arguments=(_name("A"),),
            indices=(
                QiecIndexApplication(
                    constructor="nat_add",
                    arguments=(QiecIndexName(name="n"), QiecIndexLiteral(value=1)),
                ),
            ),
        )
    )
    extent = QiecIndexApplication(
        constructor="nat_add",
        arguments=(
            QiecIndexApplication(
                constructor="nat_mul",
                arguments=(QiecIndexLiteral(value=2), QiecIndexName(name="n")),
            ),
            QiecIndexLiteral(value=1),
        ),
    )
    assert fin == _plain(
        QiecTypeApplication(
            constructor="Real", static_arguments=(QiecFinType(extent=extent),)
        )
    )


def test_a_static_argument_reads_size_operands_kind_neutrally() -> None:
    decl = _computation(
        parse(
            "define f(x : Int) : Int !{} =\n"
            "    let a <- g[n + 1, (n + 1) * 2](x)\n"
            "    return a\n"
        )
    )
    assert isinstance(decl.body, QiecBindComputation)
    call = decl.body.first
    assert isinstance(call, QiecCallComputation)
    succ = QiecSumType(summands=(_name("n"), QiecIndexLiteral(value=1)))
    assert [_plain(s) for s in call.static_arguments] == [
        _plain(succ),
        _plain(QiecProductType(components=(succ, QiecIndexLiteral(value=2)))),
    ]


def test_program_statics_are_static_arguments() -> None:
    program = _program(
        parse(
            "program p(x) : A -> B\n"
            "    let y <- program inner[2 * T, 3]()\n"
            "    return y\n"
        )
    )
    (step,) = program.draws
    assert isinstance(step, SampleStep)
    assert [_plain(s) for s in step.static_args] == [
        _plain(QiecProductType(components=(QiecIndexLiteral(value=2), _name("T")))),
        _plain(QiecIndexLiteral(value=3)),
    ]


@pytest.mark.parametrize(
    ("source", "line", "col"),
    [
        ("define f(x : A * 2) : Int !{} =\n    return 0\n", 1, 17),
        ("define f(x : Int) : A + 1 !{} =\n    return 0\n", 1, 24),
    ],
)
def test_a_size_where_a_type_is_expected_is_refused_at_the_size(
    source: str, line: int, col: int
) -> None:
    with pytest.raises(ParseError) as raised:
        parse(source)
    message = str(raised.value)
    assert f"line {line}, col {col}" in message
    assert "is a size, but a type is expected here" in message


def test_a_bare_size_is_not_a_type() -> None:
    with pytest.raises(ParseError) as raised:
        parse("define f(x : 2) : Int !{} =\n    return 0\n")
    assert "syntax error at line 1, col 9" in str(raised.value)


def test_arities_are_comma_lists_and_a_constant_is_its_sort() -> None:
    module = parse(
        "family Pair : Type\n"
        "    constructor MkPair : A, B -> Pair\n"
        "    constructor Packed : A * B -> Pair\n"
        "    constructor Empty : Pair\n"
        "\n"
        "effect Cell\n"
        "    get : Int\n"
        "    apply : (Int -> Int), Int -> Int\n"
    )
    family, effect = module.statements
    assert isinstance(family, QiecFamilyDecl)
    mk, packed, empty = family.constructors
    assert [_plain(a) for a in mk.arguments] == [_plain(_name("A")), _plain(_name("B"))]
    assert [_plain(a) for a in packed.arguments] == [
        _plain(QiecProductType(components=(_name("A"), _name("B"))))
    ]
    assert empty.arguments == ()
    assert isinstance(effect, QiecEffectDecl)
    get, apply = effect.operations
    assert get.arguments == ()
    assert len(apply.arguments) == 2
    assert isinstance(apply.arguments[0], QiecFunctionType)


def test_positional_constructors_and_named_arguments() -> None:
    decl = _computation(
        parse(
            "define h(v : Int) : Int !{} =\n"
            "    let b = reindex_axis[Fin 6](x, axis=0)\n"
            "    case v\n"
            "        inj[1](a) =>\n"
            "            return 1\n"
        )
    )
    assert isinstance(decl.body, QiecPureBinding)
    value = decl.body.value
    assert isinstance(value, QiecConstructorValue)
    assert value.field_names == ("", "axis")
    case = decl.body.then
    assert isinstance(case, QiecCaseComputation)
    (branch,) = case.branches
    assert isinstance(branch.pattern, QiecConstructorPattern)
    assert branch.pattern.positions == (1,)


def test_a_program_returns_variables_a_value_or_labelled_outputs() -> None:
    def returned(body: str) -> ProgramDecl:
        return _program(parse(f"program p(x) : A -> B\n    return {body}\n"))

    assert returned("x").return_vars == ("x",)
    assert returned("(x, y)").return_vars == ("x", "y")
    expression = returned("x + y")
    assert expression.return_vars == (RETURNED_VALUE,)
    assert isinstance(expression.return_value, LetExprBinOp)
    binding = expression.draws[-1]
    assert isinstance(binding, LetStep)
    assert (binding.name, binding.value) == (RETURNED_VALUE, expression.return_value)
    one = returned("(effects: theta,)")
    assert one.return_labels == ("effects",)
    assert one.return_vars == ("theta",)


def test_the_object_constructors_of_the_ast_are_the_grammar_s() -> None:
    """The constructor literals of the object-space nodes are the grammar's choices."""
    for model, grammar in (
        (ContinuousConstructor, CONTINUOUS_CONSTRUCTORS),
        (DiscreteConstructor, DISCRETE_CONSTRUCTORS),
    ):
        annotation = model.__field_specs__["constructor"].annotation
        assert frozenset(typing.get_args(annotation)) == grammar


def test_a_signature_is_refined_by_alphabet_and_family_constraints() -> None:
    """Both constraint forms mix in one list and keep their order."""
    (binder,) = _computation(
        parse(
            "define respond(module T : Task with alphabet Input = K.Input"
            " with family Score = K.Score, x : Int) : Int !{} =\n"
            "    return x\n"
        )
    ).module_parameters
    alphabet, family = binder.constraints
    assert isinstance(alphabet, QiecModuleAlphabetSharing)
    assert (alphabet.name, alphabet.alphabet) == ("Input", "K.Input")
    assert isinstance(family, QiecModuleSharing)
    assert family.name == "Score"


def test_an_object_may_be_declared_by_the_space_complex_n() -> None:
    (obs, grid) = parse(
        "object Obs : Complex 2\nobject Grid : Complex n m\n"
    ).statements
    for decl, args in ((obs, ("2",)), (grid, ("n", "m"))):
        assert isinstance(decl, ObjectDecl)
        assert isinstance(decl.init, TypeFromExpr)
        assert isinstance(decl.init.expr, ContinuousConstructor)
        assert decl.init.expr.constructor == "Complex"
        assert decl.init.expr.args == args


CASES: dict[str, tuple[str, str]] = {
    "sums-and-products": (
        "define f(v : (A + B) + C, w : A + B * C, x : (A * B) * C) : A * B + C -> D !{} =\n"
        "    return g\n",
        "define f(v : (A + B) + C, w : A + B * C, x : (A * B) * C) : A * B + C -> D !{} =",
    ),
    "size-terms": (
        "define f(v : Vec[A](n + 1), w : Real[Fin (2 * (n + 1))]) : Real !{} =\n"
        "    let a <- g[n + 1, (n + 1) * 2](x)\n"
        "    return a\n",
        "    let a <- g[n + 1, (n + 1) * 2](x)",
    ),
    "arities": (
        "family Pair : Type\n"
        "    constructor MkPair : A, B -> Pair\n"
        "    constructor Packed : A * B -> Pair\n"
        "    constructor Empty : Pair\n"
        "\n"
        "effect Cell\n"
        "    get : Int\n"
        "    apply : (Int -> Int), Int -> Int\n",
        "    apply : (Int -> Int), Int -> Int",
    ),
    "positional-constructors": (
        "define h(v : Int) : Int !{} =\n"
        "    let b = reindex_axis[Fin 6](x, axis=0)\n"
        "    let p = case { inj[0](a) => 1.0, inj[1](b) => 2.0 }\n"
        "    case v\n"
        "        inj[1](a) =>\n"
        "            return 1\n",
        "    let b = reindex_axis[Fin 6](x, axis=0)",
    ),
    "program-statics": (
        "program p(x) : A -> B\n    let y <- program inner[2 * T, 3]()\n    return y\n",
        "    let y <- program inner[2 * T, 3]()",
    ),
    "one-labelled-output": (
        "program p(x) : A -> B\n    return (effects: theta,)\n",
        "    return (effects: theta,)",
    ),
    "complex-object-space": (
        "object Obs : Complex 2\n",
        "object Obs : Complex 2",
    ),
    "alphabet-sharing-functor": (
        "module Mixed(K : Task, T : Task with alphabet Input = K.Input"
        " with family Score = K.Score) : Out\n"
        "    export define size(n : Int) : Int !{} =\n"
        "        return n\n",
        "T : Task with alphabet Input = K.Input with family Score = K.Score",
    ),
    "alphabet-sharing-module-parameter": (
        "define respond(module T : Task with alphabet Input = K.Input, x : Int)"
        " : Int !{} =\n"
        "    return x\n",
        "module T : Task with alphabet Input = K.Input, x : Int",
    ),
    "alphabet-sharing-signature": (
        "signature Pair = Task with alphabet Input = K.Input"
        " with alphabet Response = K.Response\n",
        "Task with alphabet Input = K.Input with alphabet Response = K.Response",
    ),
    "returned-expression": (
        "program p(x) : A -> B\n    return x + y\n",
        "    return x + y",
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_form_round_trips_through_the_emitter(name: str) -> None:
    source, spelling = CASES[name]
    emitted = module_to_source(parse(source))
    assert spelling in emitted
    assert _tree(emitted) == _tree(source)
    assert module_to_source(parse(emitted)) == emitted
