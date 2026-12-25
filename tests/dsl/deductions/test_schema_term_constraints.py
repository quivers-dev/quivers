"""Constraints on the terms a rule schema's variables take.

A ``rules`` line, or an ``extends S[...]``, may equate a variable of a
schema with a term. The instance is then the rule with the most general
solution of the equations substituted, so it derives exactly what the rule
written out by hand derives. Each way to satisfy a disjunction is one
instance, and no derivation is counted twice.
"""

from __future__ import annotations

import math

import pytest

from quivers.dsl import Compiler, CompileError, parse
from quivers.dsl.ast_nodes import (
    DeductionDecl,
    ObjectEffectApply,
    ObjectExpr,
    ObjectOffset,
    QiecComputationDecl,
    TypeName,
)
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.emit import _emit_object_expr, _emit_statement
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.schema_restrictions import TermEquation, solve
from tests.dsl.deductions._support import deduction_system

HEAD = """\
index Dir = Fwd | Bwd

object Token : FinSet 2

"""

APPLICATION = (
    HEAD
    + """deduction G : Token -> Token [start=S]
    atoms S, NP, PP, Fwd, Bwd, span, w
    rule apply[e : Dir] : span(I, K, e(X, Y)), span(K, J, Y) |- span(I, J, X)
    rules apply[e in {Fwd}] where Y == NP
    lexicon
        "runs" : Fwd(S, NP) = w
        "kim" : NP = w
"""
)


def _rules(module: str, files: dict[str, str] | None = None) -> dict[str, str]:
    """Each rule of the one deduction of a source, by name, as text."""
    flat = (
        parse(module)
        if files is None
        else interpret_source(module, loader=MappingLoader(files)).module
    )
    (deduction,) = [
        statement
        for statement in compose_deductions(flat).statements
        if isinstance(statement, DeductionDecl)
    ]
    return {
        rule.name: ", ".join(map(_emit_object_expr, rule.premises))
        + " |- "
        + _emit_object_expr(rule.conclusion)
        for rule in deduction.rules
    }


def _constrained(line: str, atoms: str = "S, NP, PP, Fwd, Bwd, span, w") -> str:
    """The application grammar with another ``rules`` line."""
    return APPLICATION.replace("rules apply[e in {Fwd}] where Y == NP", line).replace(
        "atoms S, NP, PP, Fwd, Bwd, span, w", f"atoms {atoms}"
    )


def test_an_equation_puts_its_term_in_every_pattern_of_the_instance() -> None:
    assert _rules(APPLICATION) == {
        "apply_Fwd_Y_NP": "span(I, K, Fwd(X, NP)), span(K, J, NP) |- span(I, J, X)"
    }


@pytest.mark.parametrize("category, weight", [("NP", 0.0), ("PP", -math.inf)])
def test_the_instance_derives_what_the_written_rule_derives(
    category: str, weight: float
) -> None:
    source = APPLICATION.replace("Fwd(S, NP)", f"Fwd(S, {category})").replace(
        '"kim" : NP', f'"kim" : {category}'
    )
    written = source.replace(
        "    rule apply[e : Dir] : span(I, K, e(X, Y)), span(K, J, Y) |- span(I, J, X)\n"
        "    rules apply[e in {Fwd}] where Y == NP\n",
        "    rule apply_np : span(I, K, Fwd(X, NP)), span(K, J, NP) |- span(I, J, X)\n",
    )
    assert written != source
    for text in (source, written):
        view = deduction_system(text, "G")(["runs", "kim"])
        assert float(view.goal_weight().detach()) == weight


def test_each_alternative_is_an_instance_where_its_parameters_admit_it() -> None:
    assert _rules(
        _constrained("rules apply where Y == NP || Y == Fwd(X, NP) && e == Fwd")
    ) == {
        "apply_Fwd_Y_NP": "span(I, K, Fwd(X, NP)), span(K, J, NP) |- span(I, J, X)",
        "apply_Fwd_Y_Fwd_X_NP": "span(I, K, Fwd(X, Fwd(X, NP))), "
        "span(K, J, Fwd(X, NP)) |- span(I, J, X)",
        "apply_Bwd_Y_NP": "span(I, K, Bwd(X, NP)), span(K, J, NP) |- span(I, J, X)",
    }


@pytest.mark.parametrize(
    "condition",
    ["Y == NP && X == S || Y == NP", "Y == NP || Y == NP && X == S"],
)
def test_an_alternative_inside_another_adds_no_instance(condition: str) -> None:
    assert list(
        _rules(_constrained(f"rules apply[e in {{Fwd}}] where {condition}"))
    ) == ["apply_Fwd_Y_NP"]


def test_an_alternative_on_parameters_alone_admits_the_whole_instance() -> None:
    assert list(_rules(_constrained("rules apply where Y == NP || e == Fwd"))) == [
        "apply_Fwd",
        "apply_Bwd_Y_NP",
    ]


def test_an_equation_between_variables_keeps_the_one_bound_first() -> None:
    assert _rules(_constrained("rules apply[e in {Fwd}] where Y == X")) == {
        "apply_Fwd_Y_X": "span(I, K, Fwd(X, X)), span(K, J, X) |- span(I, J, X)"
    }


def test_an_equation_no_term_satisfies_admits_no_instance() -> None:
    assert (
        _rules(_constrained("rules apply where X == Fwd(X, Y) || Y == NP && Y == S"))
        == {}
    )


def test_an_equation_on_a_sequence_drops_the_instances_too_short_for_it() -> None:
    source = HEAD + (
        "deduction G : Token -> Token\n"
        "    atoms S, NP, Fwd, Bwd, span\n"
        "    rule comp[n : Nat] : span(I, K, Fwd(X, Y)), span(K, J, Y |Fwd Z ... n) "
        "|- span(I, J, X |Fwd Z ... n)\n"
        "    rules comp[n <= 2] where Z_2 == NP\n"
    )
    instance = {
        "comp_2_Z_2_NP": "span(I, K, Fwd(X, Y)), span(K, J, Fwd(Fwd(Y, Z_1), NP)) "
        "|- span(I, J, Fwd(Fwd(X, Z_1), NP))"
    }
    assert _rules(source) == instance
    joined = source.replace("[n <= 2] where Z_2 == NP", " where n <= 2 && Z_2 == NP")
    assert joined != source
    assert _rules(joined) == instance


@pytest.mark.parametrize(
    "line, message",
    [
        ("rules apply where Q == S", "has no parameter or variable 'Q'"),
        ("rules apply where Y == N", "'N' is no parameter or variable of the schema"),
        ("rules apply where Y != NP", "write it in the schema's `when` condition"),
        ("rules apply where not (Y == NP)", "excludes a term"),
        ("rules apply where Y < NP", "is no condition on a term"),
        ("rules apply where Y == NP * 2", "is no term"),
        ("rules apply where Y == NP || X == S", "which have a common instance"),
    ],
)
def test_a_constraint_no_instance_states_is_refused(line: str, message: str) -> None:
    with pytest.raises(CompositionError) as refusal:
        compose_deductions(parse(_constrained(line)))
    assert message in str(refusal.value)
    assert "apply" in str(refusal.value)
    assert refusal.value.line == 8


CORE = (
    HEAD
    + """deduction signature Core
    atoms Fwd, Bwd, span
    rule apply[e : Dir] : span(I, K, e(X, Y)), span(K, J, Y) |- span(I, J, X)
    rules apply

deduction G : Token -> Token
    extends Core[Y == NP]
    atoms S, NP
"""
)


def test_an_extension_restricts_by_the_symbols_of_the_extending_deduction() -> None:
    assert _rules(CORE) == {
        "apply_Fwd_Y_NP": "span(I, K, Fwd(X, NP)), span(K, J, NP) |- span(I, J, X)",
        "apply_Bwd_Y_NP": "span(I, K, Bwd(X, NP)), span(K, J, NP) |- span(I, J, X)",
    }


def test_an_extension_is_read_where_a_signature_writes_it() -> None:
    source = CORE.replace(
        "deduction G : Token -> Token\n    extends Core[Y == NP]\n    atoms S, NP\n",
        "deduction signature Narrow\n    extends Core[Y == NP]\n    atoms NP\n\n"
        "deduction G : Token -> Token\n    extends Narrow\n    atoms Y\n",
    )
    assert source != CORE
    assert _rules(source) == _rules(CORE)


@pytest.mark.parametrize(
    "edit, message",
    [
        (("Y == NP", "Y == N"), "names 'N', which is no parameter or variable"),
        (("Y == NP", "Y == N(NP)"), "names 'N', which is no parameter or variable"),
        (("atoms S, NP", "atoms S, NP, Y"), "'Y' is a variable of the schema and"),
    ],
)
def test_an_extension_naming_no_one_thing_is_refused(
    edit: tuple[str, str], message: str
) -> None:
    with pytest.raises(CompositionError, match=message):
        compose_deductions(parse(CORE.replace(*edit)))


DATA = """\
import std.semiring

object Token : FinSet 2

family Cat : Type
    constructor N : Cat
    constructor Over : Cat, Cat -> Cat
family Mode : Type
    constructor Plain : Mode

deduction G[W = std.semiring.Boolean] : Token -> Token
    atoms a
    constructor has : Nat, Cat -> Item
    constructor mode : Mode -> Item
    rule step[n : Nat] : has(I, X), mode(M) |- has(I + 1, X) when I < 3
    rules step[n <= 0] where X == N
"""


def test_a_constraint_names_the_constructors_of_the_data_items_hold() -> None:
    assert _rules(DATA.replace("X == N", "X == Over(N, Cat.N) && I == 2")) == {
        "step_0_I_2_X_Over_N_N": "has(2, Cat::Over(Cat::N, Cat::N)), mode(M) "
        "|- has(3, Cat::Over(Cat::N, Cat::N))"
    }


@pytest.mark.parametrize(
    "term, message",
    [
        ("a", "'a' is an atom of sort Item, written where a Cat is expected"),
        ("Plain", "'Mode.Plain' is a constructor of Mode, written where"),
        ("Over(N, Plain)", "'Mode.Plain' is a constructor of Mode, written where"),
        ("Over", "takes 2 arguments and is written with none"),
        ("3", "the numeral 3 is written where a Cat is expected"),
    ],
)
def test_a_term_a_slot_cannot_hold_is_refused_where_it_is_written(
    term: str, message: str
) -> None:
    source = DATA.replace("X == N", f"X == {term}")
    with pytest.raises(CompositionError) as refusal:
        compose_deductions(parse(source))
    assert message in str(refusal.value)
    assert refusal.value.line == 16


def test_a_constructor_two_types_share_is_named_through_its_type() -> None:
    shared = DATA.replace("constructor Plain : Mode", "constructor N : Mode")
    with pytest.raises(CompositionError, match="write Cat.N or Mode.N"):
        compose_deductions(parse(shared))
    assert list(_rules(shared.replace("X == N", "X == Cat.N"))) == ["step_0_X_N"]


def test_an_equation_reaches_the_condition_of_the_instance() -> None:
    flat = compose_deductions(parse(DATA.replace("X == N", "I == 2")))
    (condition,) = [
        statement
        for statement in flat.statements
        if isinstance(statement, QiecComputationDecl)
    ]
    assert condition.name == "G.when_step_0_I_2"
    assert "return 2 < 3" in _emit_statement(condition, 0)


def test_a_position_past_a_term_is_refused() -> None:
    with pytest.raises(CompositionError) as refusal:
        compose_deductions(parse(DATA.replace("X == N", "I == Over(N, N)")))
    assert "`I + 1` is a position, and a constraint makes 'I' the term" in str(
        refusal.value
    )


LOGIC = """\
import std.semiring

object Token : FinSet 2

syntax Logic
    sorts
        Term : object
        Formula : object
    constructors
        c : Term
        P : Term -> Formula
        All : (x : Term).Formula -> Formula

deduction G[W = std.semiring.Boolean] : Token -> Token
    atoms y
    constructor hyp : Logic.Formula, Item -> Item
    constructor at : Nat, Logic.Formula -> Item
    rule vacuous[n : Nat] : hyp(All(x. B), C) |- hyp(B, C)
    rule spec[n : Nat] : hyp(All(x. M[x]), C) |- hyp(M[c], C)
    rule pick[n : Nat, T : Logic.Formula[N]] : at(N, T) |- at(N, T)
    rule scored[n : Nat] : at(N, F) |- at(N, F) #[weight = scale]
"""


@pytest.mark.parametrize(
    "line, message",
    [
        (
            "vacuous[n <= 0] where B == P(x)",
            "the scope of argument 1 of 'All' binds 'x', which is an atom",
        ),
        (
            "spec[n <= 0] where M == P(c)",
            "restricts 'M', which the schema instantiates at terms",
        ),
        (
            "pick[n <= 0] where T == P(c)",
            "restricts 'T', whose sort bounds the variables of what it matches",
        ),
        (
            "pick[n <= 0] where N == 1",
            "restricts 'N', which bounds the sort of 'T'",
        ),
        (
            "scored[n <= 0] where F == P(c)",
            "restricts 'F', and the schema's `weight` option names a computation",
        ),
    ],
)
def test_a_variable_no_term_replaces_is_refused(line: str, message: str) -> None:
    source = LOGIC.replace("atoms y", "atoms x") if "(x)" in line else LOGIC
    with pytest.raises(CompositionError) as refusal:
        compose_deductions(parse(f"{source}    rules {line}\n"))
    assert message in str(refusal.value)


@pytest.mark.parametrize(
    "constraint, conclusion",
    [("", "C"), (" where C == x", "x")],
)
def test_a_scope_of_a_signature_binds_no_symbol_of_the_extending_deduction(
    constraint: str, conclusion: str
) -> None:
    source = (
        LOGIC.partition("deduction G")[0]
        + """deduction signature Core
    constructor hyp : Logic.Formula, Item -> Item
    rule vacuous[n : Nat] : hyp(All(x. B), C) |- hyp(All(x. All(x1. B)), C)

deduction G[W = std.semiring.Boolean] : Token -> Token
    extends Core
    atoms x
    rules vacuous[n <= 0]"""
        + f"{constraint}\n"
    )
    (rule,) = _rules(source).values()
    assert rule == (
        f"hyp(Logic.Formula::All(x2. B), {conclusion}) |- "
        f"hyp(Logic.Formula::All(x2. Logic.Formula::All(x1. B)), {conclusion})"
    )


CATEGORIES = """\
export family Cat : Type
    constructor N : Cat
    constructor S : Cat
    constructor Over : Cat, Cat -> Cat
"""

LIBRARY = """
import std.semiring
import cats as C

export deduction signature Core
    constructor has : Int, Int, C.Cat -> Item
    rule apply[n : Nat] : has(I, K, C.Over(X, Y)), has(K, J, Y) |- has(I, J, X)

export deduction signature Applied
    extends Core
    rules apply[n <= 0] where Y == C.N

export deduction signature Narrow
    extends Core[Y == C.N]
    rules apply[n <= 0]
"""


@pytest.mark.parametrize(
    "imports, body, name",
    [
        ("", "extends K.Applied", "apply_0_Y_N"),
        ("", "extends K.Narrow", "apply_0_Y_N"),
        (
            "import cats as C\n",
            "extends K.Core\n    rules apply[n <= 0] where Y == C.Over(C.N, C.Cat.S)",
            "apply_0_Y_Over_N_S",
        ),
        (
            "import cats as C\nopen C (N, Over)\n",
            "extends K.Core\n    rules apply[n <= 0] where Y == Over(N, X)",
            "apply_0_Y_Over_N_X",
        ),
        (
            "import cats as C\nopen C (N)\n",
            "extends K.Core[X == C.S && Y == N]\n    rules apply[n <= 0]",
            "apply_0_X_S_Y_N",
        ),
    ],
)
def test_a_constraint_is_read_in_the_module_that_writes_it(
    imports: str, body: str, name: str
) -> None:
    source = (
        f"import std.semiring\nimport core as K\n{imports}\n"
        "object Token : FinSet 2\n\n"
        f"deduction G[W = std.semiring.Boolean] : Token -> Token\n    {body}\n"
    )
    files = {"cats": CATEGORIES, "core": LIBRARY}
    assert list(_rules(source, files)) == [name]
    module = interpret_source(source, loader=MappingLoader(files)).module
    Compiler(module).compile()


def test_a_library_schema_holds_the_librarys_own_data() -> None:
    library = (
        "import std.semiring\n\n" + CATEGORIES + LIBRARY.split("import cats as C\n")[1]
    )
    source = (
        "import std.semiring\nimport core as K\n\nobject Token : FinSet 2\n\n"
        "deduction G[W = std.semiring.Boolean] : Token -> Token\n"
        "    extends K.Core\n    rules apply[n <= 0] where Y == K.N\n"
    )
    files = {"core": library.replace("C.", "")}
    assert list(_rules(source, files)) == ["apply_0_Y_N"]
    module = interpret_source(source, loader=MappingLoader(files)).module
    Compiler(module).compile()


def test_a_constructor_not_imported_is_not_in_scope() -> None:
    source = (
        "import std.semiring\nimport core as K\n\nobject Token : FinSet 2\n\n"
        "deduction G[W = std.semiring.Boolean] : Token -> Token\n"
        "    extends K.Core\n    rules apply[n <= 0] where Y == N\n"
    )
    with pytest.raises(CompositionError, match="'N' is no parameter or variable"):
        _rules(source, {"cats": CATEGORIES, "core": LIBRARY})


def test_the_compiler_locates_a_constraint_it_refuses() -> None:
    with pytest.raises(CompileError, match="line 8"):
        Compiler(parse(_constrained("rules apply where Y != NP"))).compile()


def _name(name: str) -> ObjectExpr:
    return TypeName(name=name)


def _apply(head: str, *arguments: ObjectExpr) -> ObjectExpr:
    return ObjectEffectApply(effect=head, args=arguments)


@pytest.mark.parametrize(
    "equations, solution",
    [
        ([(_name("X"), _name("Y"))], {"Y": "X"}),
        ([(_name("X"), _apply("f", _name("X")))], None),
        ([(_name("a"), _name("b"))], None),
        ([(_apply("f", _name("X")), _apply("g", _name("X")))], None),
        (
            [
                (_name("X"), _apply("f", _name("Y"))),
                (_name("Y"), _apply("g", _name("Z"))),
            ],
            {"X": "f(g(Z))", "Y": "g(Z)"},
        ),
        (
            [
                (_name("X"), _apply("f", _name("Y"))),
                (_name("Y"), _apply("g", _name("X"))),
            ],
            None,
        ),
        ([(ObjectOffset(variable="X", offset=1), _name("3"))], {"X": "2"}),
        ([(ObjectOffset(variable="X", offset=3), _name("2"))], None),
        (
            [
                (
                    ObjectOffset(variable="X", offset=1),
                    ObjectOffset(variable="Y", offset=3),
                )
            ],
            {"X": "Y + 2"},
        ),
        ([(ObjectOffset(variable="X", offset=1), _name("X"))], None),
        ([(ObjectOffset(variable="X", offset=1), _name("a"))], None),
    ],
)
def test_equations_have_their_most_general_solution(
    equations: list[tuple[ObjectExpr, ObjectExpr]], solution: dict[str, str] | None
) -> None:
    for flip in (False, True):
        found = solve(
            [
                TermEquation(left=right, right=left)
                if flip
                else TermEquation(left=left, right=right)
                for left, right in equations
            ],
            ("X", "Y", "Z"),
        )
        assert (
            None
            if found is None
            else {name: _emit_object_expr(term) for name, term in found.items()}
        ) == solution
