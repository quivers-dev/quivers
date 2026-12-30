"""Interpretations over a functor's deduction parameter.

``interpret n : K -> T`` over ``K : Deduction[W = I] extends S`` is checked
once at the functor: every rule and structural law of ``S`` and the fact leaf
has a clause whose operation takes what it offers, with ``K``'s items
abstract. At an application it is the interpretation of the argument with the
clauses whose rule, law or leaf the argument has, so it gives the values of
the interpretation written over the argument, and an argument with a rule,
law or lexicon the clauses leave out is refused where the functor is applied.
"""

from __future__ import annotations

import pytest

from quivers.dsl.ast_nodes import QiecInterpretationDecl
from quivers.dsl.loading import check_module_language
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.transpile import UnsupportedConstruct, available_targets, transpile
from tests.dsl.deductions.test_deduction_bounds import _outcomes

CALCULI = """import std.semiring

theory Commutative
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
    equations
        exchange : fork(x, y) = fork(y, x)

object Domain : FinSet 2

export deduction signature S
    atoms fork, hyp, s, pair, done, more, a, b
    rule seed : |- s(fork(hyp(a), hyp(b)))
    rule split : s(fork(hyp(X), Y)) |- pair(X, Y)
    rule finish : pair(b, Z) |- done

export view swaps : Commutative -> S
    Structure => Item
    fork(x, y) => fork(x, y)

export deduction signature C
    extends S, swaps

export deduction Plain[W = std.semiring.Boolean] : Domain -> Domain
    extends S

export deduction Swapping[W = std.semiring.Boolean] : Domain -> Domain
    extends S, swaps

export deduction Longer[W = std.semiring.Boolean] : Domain -> Domain
    extends S
    rule grow : pair(X, Y), s(Z) |- more
"""

SIZES = """
module Sizes(K : Deduction[W = std.semiring.Boolean] extends S)
    export interpret size : K -> Int
        rule seed = zero
        rule split = heads
        rule finish = step
        rule grow = both
        rule exchange = swapped
        axiom fact = given

    define zero() : Int !{} =
        return 0

    define step(n : Int) : Int !{} =
        return n + 1

    define heads(x : K.Item, y : K.Item, n : Int) : Int !{} =
        return n + 10

    define both(m : Int, n : Int) : Int !{} =
        return m + n + 100

    define swapped(n : Int, direction : String, steps : K.StructuralSubstitution, position : K.StructuralPosition) : Int !{} =
        return n + 1000

    define given(item : K.Item, index : Int) : Int !{} =
        return 10000 * (index + 1)

    export define measure(goal : K.Item, facts : K.WeightedItems) : Int !{} =
        let result <- K.Certificate.search(facts, goal, 20, 1000, K.SearchOrder.Earliest)
        case result
            K.WitnessResult.Proved(proof) =>
                size(proof)
            _ =>
                return -1
"""

DIRECT = """
interpret direct : Longer -> Int
    rule seed = zero
    rule split = heads
    rule finish = step
    rule grow = both
    axiom fact = given

define zero() : Int !{} =
    return 0

define step(n : Int) : Int !{} =
    return n + 1

define heads(x : Longer.Item, y : Longer.Item, n : Int) : Int !{} =
    return n + 10

define both(m : Int, n : Int) : Int !{} =
    return m + n + 100

define given(item : Longer.Item, index : Int) : Int !{} =
    return 10000 * (index + 1)

define measured(goal : Longer.Item, facts : Longer.WeightedItems) : Int !{} =
    let result <- Longer.Certificate.search(facts, goal, 20, 1000, Longer.SearchOrder.Earliest)
    case result
        Longer.WitnessResult.Proved(proof) =>
            direct(proof)
        _ =>
            return -1
"""

WORDS = """
export deduction Words[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    extends S
    lexicon
        "left" : a = b #[entry=left]
"""

# Without `measure`, whose search a deduction with a lexicon does not have.
FOLDS = SIZES[: SIZES.index("    export define measure")]


def _refusal(source: str) -> ModuleError | QiecDiagnosticError:
    """The refusal of a program's module layer, its generic code checked.

    Parameters
    ----------
    source : str
        The root module.

    Returns
    -------
    ModuleError or QiecDiagnosticError
        The refusal.
    """
    with pytest.raises((ModuleError, QiecDiagnosticError)) as raised:
        _check(source)
    return raised.value


def _check(source: str) -> None:
    """Check a program's generic code, running nothing.

    Parameters
    ----------
    source : str
        The root module.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    check_module_language(flat, module_name="main", file_path="main.qvr")


def _line(source: str, text: str) -> int:
    """The number of the last line of a source that contains a text.

    Parameters
    ----------
    source : str
        The source.
    text : str
        The text.

    Returns
    -------
    int
        The line, counted from one.
    """
    return source[: source.rindex(text)].count("\n") + 1


def test_an_instance_folds_the_certificates_of_its_argument() -> None:
    """Each argument's rules, laws and facts are read by their clauses, and
    the values are those of the interpretation written over the argument.
    Mutation caught: a clause dropped for a rule the argument has, or
    another argument's operations used."""
    text = CALCULI + SIZES + DIRECT
    text += """
module P = Sizes(Plain)
module Q = Sizes(Swapping)
module R = Sizes(Longer)

test "without a further rule or law" =
    expect P.measure(Plain.pair(Plain.a, Plain.hyp(Plain.b)), Plain.weighted_nil) == 10
    expect P.measure(Plain.done, Plain.weighted_nil) == -1

test "a law's clause is read where the argument has the law" =
    expect Q.measure(Swapping.done, Swapping.weighted_nil) == 1011

test "a clause beyond the bound is read where the argument has the rule" =
    expect R.measure(Longer.more, Longer.weighted_nil) == 110

test "a fact leaf" =
    let facts = Plain.weighted_cons(Plain.pair(Plain.b, Plain.a), true, Plain.weighted_nil)
    expect P.measure(Plain.done, facts) == 10001

test "the interpretation written over the argument" =
    let facts = Longer.weighted_cons(Longer.pair(Longer.b, Longer.a), true, Longer.weighted_nil)
    expect R.measure(Longer.more, facts) == measured(Longer.more, facts)
    expect R.measure(Longer.done, facts) == measured(Longer.done, facts)
    expect R.measure(Longer.more, Longer.weighted_nil) == measured(Longer.more, Longer.weighted_nil)
"""
    outcomes = _outcomes(text, {})
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 5


def test_a_program_that_derives_a_class_keeps_its_bounds() -> None:
    """The meta phase writes the program anew. Mutation caught: the bound of
    an interpretation's parameter lost with the derived declarations."""
    shape = "\nfamily Shape : Type deriving (Eq)\n    constructor Dot : Shape\n"
    _check(CALCULI + shape + SIZES)


def test_an_interpretation_is_checked_with_no_application() -> None:
    """The functor's own code calls the fold at the bound."""
    _check(CALCULI + SIZES)
    wrong = SIZES.replace("                size(proof)", "                size(goal)")
    error = _refusal(CALCULI + wrong)
    assert "K.Item" in str(error) and "K.Certificate" in str(error)


BOUND_REFUSALS = {
    "an operation takes no list its rule offers": (
        "rule split = heads",
        "rule split = both",
        "operation 'both' takes (Int, Int), and rule 'split' offers "
        "(Int) or (K.Item, K.Item, Int)",
    ),
    "a rule with one binding": (
        "rule finish = step",
        "rule finish = heads",
        "rule 'finish' offers (Int) or (K.Item, Int)",
    ),
    "a rule with no premise": (
        "rule seed = zero",
        "rule seed = step",
        "operation 'step' takes (Int), and rule 'seed' offers ()",
    ),
    "the fact leaf": (
        "axiom fact = given",
        "axiom fact = step",
        "axiom 'fact' offers () or (K.Item) or (K.Item, Int)",
    ),
    "a clause written twice": (
        "        rule finish = step\n",
        "        rule finish = step\n        rule finish  = step\n",
        "duplicate interpretation for rule 'finish'",
    ),
    "a clause beyond the bound written twice": (
        "        rule grow = both\n",
        "        rule grow = both\n        rule grow  = both\n",
        "duplicate interpretation for rule 'grow'",
    ),
    "an axiom that is no certificate leaf": (
        "        axiom fact = given\n",
        "        axiom fact = given\n        axiom span = given\n",
        "unknown axiom 'span': a certificate's leaves are 'fact' and, with a "
        "lexicon, 'lexical'",
    ),
    "an operation no computation has": (
        "rule grow = both",
        "rule grow = nothing",
        "unknown interpretation operation 'nothing'",
    ),
    "an operation that returns another type": (
        "rule grow = both",
        "rule grow = text",
        "operation 'text' returns String, and the interpretation's carrier is Int",
    ),
    "an operation with static binders": (
        "rule grow = both",
        "rule grow = poly",
        "operation 'poly' binds static arguments",
    ),
}

HELPERS = """    define text(m : Int, n : Int) : String !{} =
        return ""

    define poly[A : Type](n : A) : Int !{} =
        return 1

"""


@pytest.mark.parametrize(
    ("old", "new", "message"), BOUND_REFUSALS.values(), ids=BOUND_REFUSALS
)
def test_a_clause_is_checked_at_the_bound(old: str, new: str, message: str) -> None:
    """Refused at the clause, in a program that applies the functor nowhere."""
    assert SIZES.count(old) == 1
    source = CALCULI + SIZES.replace(old, new) + HELPERS
    error = _refusal(source)
    assert isinstance(error, QiecDiagnosticError)
    assert error.code == "qiec-interpretation"
    assert message in str(error)
    clause = new.strip().split("\n")[-1].strip()
    assert error.line == _line(source, clause)


@pytest.mark.parametrize(
    ("bound", "clause", "message"),
    [
        ("S", "rule finish = step", "missing interpretation for rule 'finish'"),
        ("S", "axiom fact = given", "missing interpretation for axiom 'fact'"),
        (
            "C",
            "rule exchange = swapped",
            "missing interpretation for the structural law 'Commutative.exchange'",
        ),
    ],
    ids=["a-rule", "the-fact-leaf", "a-law"],
)
def test_every_slot_of_the_bound_has_a_clause(
    bound: str, clause: str, message: str
) -> None:
    """Refused at the interpretation, laws of the bound included."""
    sizes = SIZES.replace("extends S)", f"extends {bound})")
    _check(CALCULI + sizes)
    source = CALCULI + sizes.replace(f"        {clause}\n", "")
    error = _refusal(source)
    assert isinstance(error, QiecDiagnosticError)
    assert error.code == "qiec-interpretation"
    assert message in str(error)
    assert error.line == _line(source, "interpret size")


def test_a_law_of_the_bound_offers_its_step() -> None:
    sizes = SIZES.replace("extends S)", "extends C)")
    error = _refusal(CALCULI + sizes.replace("exchange = swapped", "exchange = heads"))
    assert (
        "rule 'exchange' offers (Int) or (Int, String, K.StructuralSubstitution, "
        "K.StructuralPosition)"
    ) in str(error)


@pytest.mark.parametrize(
    ("weights", "reason"),
    [
        ("", "leaves the weights abstract"),
        ("[W = std.semiring.Counting]", "fixes the algebra Counting on Int"),
    ],
    ids=["no-semiring", "another-algebra"],
)
def test_a_bound_without_certificates_has_no_interpretation(
    weights: str, reason: str
) -> None:
    """Refused at the interpretation with the reason the bound withholds
    its certificates."""
    source = (
        CALCULI
        + f"""
module Sizes(K : Deduction{weights} extends S)
    interpret size : K -> Int
        axiom fact = given

    define given() : Int !{{}} =
        return 1
"""
    )
    error = _refusal(source)
    assert error.code == "name-unknown"
    assert "exports no 'Certificate', which the interpretation folds" in str(error)
    assert reason in str(error)
    assert isinstance(error, ModuleError)
    assert error.diagnostic.location.line == _line(source, "interpret size")


@pytest.mark.parametrize("nested", [False, True], ids=["at-the-top", "in-a-functor"])
def test_a_module_has_no_proofs_to_interpret(nested: bool) -> None:
    source = (
        CALCULI + "\nmodule M\n    export define one() : Int !{} =\n        return 1\n"
    )
    interpretation = "interpret size : M -> Int\n    axiom fact = given\n"
    if nested:
        source += (
            "\nmodule F(K : Deduction[W = std.semiring.Boolean] extends S)\n    "
            + interpretation.replace("\n    ", "\n        ")
        )
    else:
        source += "\n" + interpretation
    error = _refusal(source)
    assert error.code == "module-application"
    assert "interpretation 'size' folds the proofs of a deduction" in str(error)
    assert "M is a module" in str(error)
    assert isinstance(error, ModuleError)
    assert error.diagnostic.location.line == _line(source, "interpret size")


def test_the_options_of_span_proof_folds_are_refused() -> None:
    """A parameter's certificates are never reindexed or scoped."""
    error = _refusal(CALCULI + SIZES.replace("size : K", "size [mapped=grown] : K"))
    assert error.code == "qiec-interpretation"
    assert "takes no options" in str(error)


APPLICATION_REFUSALS = {
    "a rule without a clause": (
        "        rule grow = both\n",
        "",
        "Longer",
        "no clause interprets rule 'grow' of Longer; its clauses for rule "
        "'exchange' name no rule, law or leaf of Longer",
    ),
    "a law without a clause": (
        "        rule exchange = swapped\n",
        "",
        "Swapping",
        "no clause interprets the structural law 'Commutative.exchange' "
        "(`rule exchange = ...`) of Swapping; its clauses for rule 'grow' "
        "name no rule, law or leaf of Swapping",
    ),
    "a lexicon without a clause": (
        "rule grow = both",
        "rule grow = both",
        "Words",
        "no clause interprets axiom 'lexical' of Words",
    ),
    "an operation the argument's rule does not offer": (
        "rule grow = both",
        "rule grow = step",
        "Longer",
        "[qiec-interpretation] operation 'Sizes(Longer).step' takes "
        "(Int), and rule 'grow' offers (Int, Int) or (Longer.Item, Longer.Item, "
        "Longer.Item, Int, Int)",
    ),
}


@pytest.mark.parametrize(
    ("old", "new", "argument", "message"),
    APPLICATION_REFUSALS.values(),
    ids=APPLICATION_REFUSALS,
)
def test_an_argument_the_clauses_do_not_cover_is_refused_where_it_is_applied(
    old: str, new: str, argument: str, message: str
) -> None:
    """Named by the application, the interpretation and the argument, while
    the arguments the clauses cover are accepted. Mutation caught: a clause
    invented for the slot, or a refusal inside the functor."""
    assert FOLDS.count(old) == 1
    prefix = CALCULI + WORDS + FOLDS.replace(old, new) + "\nmodule P = Sizes(Plain)\n"
    _check(prefix)
    source = prefix + f"module X = Sizes({argument})\n"
    error = _refusal(source)
    assert isinstance(error, ModuleError)
    assert error.code == "signature-mismatch"
    assert (f"X: interpretation 'size' over {argument}: " + message) in str(error)
    assert error.diagnostic.location.line == _line(source, "module X")


def test_a_lexical_clause_is_read_at_an_argument_with_a_lexicon() -> None:
    """The clause applies at `Words` and is unused at `Plain`."""
    folds = FOLDS.replace(
        "        axiom fact = given\n",
        "        axiom fact = given\n        axiom lexical = leaf\n",
    ) + (
        "    define leaf(item : K.Item, position : Int, entry : Int) : Int !{} =\n"
        "        return 7 + position\n"
    )
    text = CALCULI + WORDS + folds
    text += """
module X = Sizes(Words)
module P = Sizes(Plain)

define read(tokens : String[Fin 1]) : Int !{} =
    let result <- Words.Certificate.search(tokens, Words.weighted_nil, Words.a, 10, 100, Words.SearchOrder.Earliest)
    case result
        Words.WitnessResult.Proved(proof) =>
            X.size(proof)
        _ =>
            return -1
"""
    _check(text)


OUTER = """
module Outer(K : Deduction[W = std.semiring.Boolean] extends C)
    module Inner = Sizes(K)

    export define outer(goal : K.Item) : Int !{} =
        Inner.measure(goal, K.weighted_nil)

deduction Commuting[W = std.semiring.Boolean] : Domain -> Domain
    extends C
"""


def test_an_application_in_a_functor_is_checked_at_its_bound() -> None:
    """The outer parameter's law needs a clause of the inner functor, once
    for every argument. Mutation caught: an instance placed twice, once for
    each walk of the outer body."""
    text = CALCULI + SIZES + OUTER + "\nmodule O = Outer(Commuting)\n"
    text += "module Q = Sizes(Commuting)\n"
    text += (
        '\ntest "nested" =\n    expect O.outer(Commuting.done) == 1011\n'
        "    expect Q.measure(Commuting.done, Commuting.weighted_nil) == 1011\n"
    )
    assert _outcomes(text, {}) == {"nested": "passed"}
    source = CALCULI + SIZES.replace("        rule exchange = swapped\n", "") + OUTER
    error = _refusal(source)
    assert isinstance(error, ModuleError)
    assert error.code == "signature-mismatch"
    assert (
        "over K: no clause interprets the structural law 'Commutative.exchange' "
        "(`rule exchange = ...`) of K" in str(error)
    )
    assert error.diagnostic.location.line == _line(source, "module Inner")


def test_generic_code_has_the_effects_of_every_clause() -> None:
    """A clause for an extension's rule performs at the arguments that have
    the rule, so the fold's row at the parameter lists its effects. Mutation
    caught: a row read from the bound's own rules, which lets a pure caller
    pass at the functor and fail at an argument."""
    asking = (
        "\neffect Ask\n    ask : Int -> Int\n\ninstance asking : Ask\n"
        + SIZES.replace(
            "define both(m : Int, n : Int) : Int !{} =\n        return m + n + 100",
            "define both(m : Int, n : Int) : Int !{asking} =\n"
            "        let asked <- perform asking.ask(m)\n        return asked + n",
        )
    )
    error = _refusal(CALCULI + asking)
    assert isinstance(error, QiecDiagnosticError)
    assert "has effect row !{asking : Ask}, not declared row !{}" in str(error)
    _check(
        CALCULI
        + asking.replace(
            "facts : K.WeightedItems) : Int !{}",
            "facts : K.WeightedItems) : Int !{asking}",
        )
    )


COUNTED = """import std.semiring

object Domain : FinSet 1

deduction signature Counting
    atoms count
    rule next : count(N + 1) |- count(N + 2)

deduction Counted[W = std.semiring.Boolean] : Domain -> Domain
    extends Counting

module Sums(K : Deduction[W = std.semiring.Boolean] extends Counting)
    export interpret sum : K -> Int
        rule next = plus
        axiom fact = none

    define plus(n : Int, below : Int) : Int !{} =
        return n + below

    define none() : Int !{} =
        return 0

    export define total(facts : K.WeightedItems, goal : K.Item) : Int !{} =
        let result <- K.Certificate.search(facts, goal, 20, 1000, K.SearchOrder.Earliest)
        case result
            K.WitnessResult.Proved(proof) =>
                sum(proof)
            _ =>
                return -1

module S = Sums(Counted)

test "sum" =
    expect S.total(Counted.weighted_cons(Counted.count(3), true, Counted.weighted_nil), Counted.count(5)) == 5
"""


def test_a_number_written_only_in_an_offset_is_a_binding_of_its_rule() -> None:
    """The steps from 3 to 4 and to 5 bind ``N`` to 2 and to 3. Mutation
    caught: a number's type read from the positions it fills, where one
    written only as ``N + 1`` fills none."""
    assert _outcomes(COUNTED, {}) == {"sum": "passed"}


def test_a_rule_over_items_of_every_form_takes_one_clause() -> None:
    """The premise ``X`` ranges over terms and over each judgment with a
    position slot, so the rule has a node for each. Mutation caught: a slot
    named by the node, which no clause can name."""
    text = """import std.semiring

object Domain : FinSet 1

deduction signature S
    atoms a, seen
    constructor at : Nat -> Item
    rule start : |- a
    rule place : a |- at(2)
    rule look : X |- seen

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends S

define nought() : Int !{} =
    return 0

define next(n : Int) : Int !{} =
    return n + 1

module Sizes(K : Deduction[W = std.semiring.Boolean] extends S)
    interpret size : K -> Int
        rule start = nought
        rule place = next
        rule look = next
        axiom fact = nought

    export define measure(goal : K.Item) : Int !{} =
        let result <- K.Certificate.search(K.weighted_nil, goal, 10, 100, K.SearchOrder.Earliest)
        case result
            K.WitnessResult.Proved(proof) =>
                size(proof)
            _ =>
                return -1

module X = Sizes(D)

test "forms" =
    expect X.measure(D.at(2)) == 1
    expect X.measure(D.seen) >= 1
"""
    assert _outcomes(text, {}) == {"forms": "passed"}


def test_an_exported_interpretation_serves_imported_deductions() -> None:
    """The fold is a member of the application, across modules."""
    library = (
        "import std.semiring\nimport calculi as K0\n"
        + SIZES.replace("extends S)", "extends K0.S)")
    ).replace("\nmodule Sizes", "\nexport module Sizes")
    root = """import std.semiring
import calculi as D
import library as L

module Here = L.Sizes(D.Longer)

define folded(goal : D.Longer.Item) : Int !{} =
    let result <- D.Longer.Certificate.search(D.Longer.weighted_nil, goal, 20, 1000, D.Longer.SearchOrder.Earliest)
    case result
        D.Longer.WitnessResult.Proved(proof) =>
            Here.size(proof)
        _ =>
            return -1

test "imported" =
    expect folded(D.Longer.more) == 110
"""
    assert _outcomes(root, {"calculi": CALCULI, "library": library}) == {
        "imported": "passed"
    }


def test_the_interface_states_what_the_clauses_cover_beyond_the_bound() -> None:
    """A functor's interface changes with the arguments it applies to.
    Mutation caught: a clause beyond the bound added with no change a
    client can see."""

    def shown(sizes: str) -> list[str]:
        """The lines the root interface shows for the functor."""
        flat = interpret_source(CALCULI + sizes)
        (entry,) = [
            entry for entry in flat.root_interface.entries if entry.name == "Sizes"
        ]
        return entry.signature.splitlines()

    exported = SIZES.replace("\nmodule Sizes", "\nexport module Sizes")
    assert "interprets rule grow, rule exchange of K beyond S, in size" in shown(
        exported
    )
    assert not any(
        line.startswith("interprets")
        for line in shown(
            exported.replace("        rule grow = both\n", "").replace(
                "        rule exchange = swapped\n", ""
            )
        )
    )


def test_the_run_time_program_has_the_instances_alone() -> None:
    """Mutation caught: the interpretation at the bound run, or an instance
    of the run-time program missing."""
    flat = interpret_source(
        CALCULI + SIZES + "\nmodule P = Sizes(Plain)\nmodule R = Sizes(Longer)\n"
    )
    clauses = {
        statement.deduction: [clause.constructor for clause in statement.clauses]
        for statement in flat.module.statements
        if isinstance(statement, QiecInterpretationDecl)
    }
    shared = ["seed", "split", "finish"]
    assert clauses == {
        "Plain": [*shared, "fact"],
        "Longer": [*shared, "grow", "fact"],
    }
    assert flat.module.bounds == ()


def test_bound_certificate_fields_follow_the_telescope_of_each_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the private slots against two public certificate families.

    The first premise of join introduces Y before X. The second premise
    introduces M after both, and the conclusion reuses X and Y in reverse
    order. The extension adds a rule, so it can have more nodes than the
    bound. Its extra node must not become a case of the generic proof.
    """
    from quivers.dsl import _deduction_interpretations as interpretations, loads
    from quivers.dsl.compiler._deduction_presentation import deduction_presentation
    from quivers.qiec.types import INT, IndexBinder, TypeApplication

    source = """import std.semiring

object Domain : FinSet 1

deduction signature Core
    atoms a, b, seed, pair, target
    constructor tag : Nat, Item -> Item
    rule zero : |- seed(a)
    rule one : seed(X) |- pair(X, b)
    rule join : pair(Y, X), tag(M, X) |- target(X, Y)

deduction Base[W = std.semiring.Boolean] : Domain -> Domain
    extends Core

deduction Extra[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
    rule another : |- tag(1, b)

module Count(K : Deduction[W = std.semiring.Boolean] extends Core)
    export interpret count : K -> Int
        axiom fact = nil
        rule zero = nil
        rule one = identity
        rule join = combine
        rule another = nil

    define nil() : Int !{} =
        return 0

    define identity(n : Int) : Int !{} =
        return n

    define combine(x : K.Item, y : K.Item, m : Int, l : Int, r : Int) : Int !{} =
        return l + m + r

define unknown(module K : Deduction[W = std.semiring.Boolean] extends Core, p : K.Certificate) : Bool !{} =
    case p
        _ =>
            return true

module P = Count(Base)
module Q = Count(Extra)
"""
    original = interpretations.bound_slots
    seen = []

    def capture(elaborator, bound):
        slots, certificate = original(elaborator, bound)
        presentation = deduction_presentation(
            bound.declaration, defer_guards=True
        ).presentation
        assert [
            [b.name for b in r.telescope if isinstance(b, IndexBinder)]
            for r in presentation.rules
        ] == [[], ["X"], ["Y", "X", "M"]]
        seen.append(slots)
        return slots, certificate

    monkeypatch.setattr(interpretations, "bound_slots", capture)
    module = loads(source).qiec
    assert module is not None
    (slots,) = seen
    assert slots.extensible
    assert [node.name for node in slots.nodes] == [
        "Certificate.fact",
        "Certificate.rule.zero",
        "Certificate.rule.one",
        "Certificate.rule.join",
    ]
    constructors = {c.name: c for c in module.constructors}
    assert "Extra.Certificate.rule.another" in constructors
    assert "Base.Certificate.rule.another" not in constructors
    for node in slots.nodes:
        for name in ("Base", "Extra"):
            concrete = constructors[f"{name}.{node.name}"]
            assert [f.name for f in node.fields] == [f.name for f in concrete.fields]
            for abstract, actual in zip(node.fields, concrete.fields, strict=True):
                if abstract.type == INT:
                    assert actual.type == INT
                else:
                    assert isinstance(abstract.type, TypeApplication)
                    assert isinstance(actual.type, TypeApplication)
                    sort = abstract.type.constructor.name.removeprefix("main.Count#K:")
                    assert sort in {"Item", "Certificate"}
                    assert actual.type.constructor.name == f"{name}.{sort}"


@pytest.mark.parametrize("target", available_targets())
def test_a_target_treats_an_instance_as_the_interpretation_over_its_argument(
    target: str,
) -> None:
    """A program that calls the fold through the functor and one that calls the
    interpretation written over the argument get the same refusal, which names
    the capability the target lacks. Mutation caught: a target that reads the
    instance as another construct, or drops it."""
    program = """
object Trial : FinSet 1
object Count : Int

program scored() : Trial -> Count
    let n <- {call}(Longer.more, Longer.weighted_nil)
    return n

export scored
"""
    sources = (
        CALCULI
        + SIZES
        + "\nmodule R = Sizes(Longer)\n"
        + program.format(call="R.measure"),
        CALCULI + DIRECT + program.format(call="measured"),
    )
    refusals = []
    for source in sources:
        flat = interpret_source(source, loader=MappingLoader({}))
        with pytest.raises(UnsupportedConstruct, match="deduction-outcomes") as raised:
            transpile(flat.module, target=target)
        refusals.append(str(raised.value))
    assert refusals[0] == refusals[1]
