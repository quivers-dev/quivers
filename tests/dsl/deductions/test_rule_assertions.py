"""Static assertions about a deduction's rules.

A calculus states that its rules keep the count of each formula: the count of
a sequent is the count of its antecedent less that of its succedent, a fork
adds, a division subtracts, and a rule keeps the count when its conclusion's
is the sum of its premises'. The predicate is meta code over the reflected
rules, so weakening, contraction and expansion are refused at the rule, a
permutative law passes the same test, and nothing in the compiler counts.
"""

from __future__ import annotations

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import loads, parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.ast_nodes.qiec import QiecComputationDecl
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.emit import module_to_source
from quivers.dsl.meta.phase import checked_library
from quivers.dsl.meta.rule_sets import reflect_rules
from quivers.dsl.meta.universe import MetaUniverse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.evaluator import RuntimeConstructor

HEADER = """import std.semiring

object Domain : FinSet 1

"""

FORMULAS = """family Direction : Type deriving (Eq, Show)
    constructor Leftward : Direction
    constructor Rightward : Direction

family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Slash : Direction, Formula, Formula -> Formula

"""

COUNT = """meta define conserves(calculus : RuleSet) : RuleVerdict !{} =
    case calculus
        RuleSet(rules, laws, _) =>
            let stated <- equations(laws)
            case stated
                RulesHold =>
                    sequents(rules)
                RuleFails(_, _) =>
                    return stated

meta define sequents(rules : Seq[RuleDesc]) : RuleVerdict !{} =
    case rules
        SeqNil =>
            return RulesHold
        SeqCons(RuleDesc(name, _, telescope, premises, conclusion, _, _), rest) =>
            let kept <- balanced(telescope, premises, conclusion)
            if kept then
                sequents(rest)
            else
                return RuleFails(name, "its conclusion does not count as its premises do")

meta define balanced(telescope : Seq[SynBinder], premises : Seq[RuleTerm], conclusion : RuleTerm) : Bool !{} =
    case telescope
        SeqNil =>
            return true
        SeqCons(BindIndex(x, _), rest) =>
            let before <- total(x, premises)
            let after <- count(x, conclusion)
            let others <- balanced(rest, premises, conclusion)
            return before == after && others
        SeqCons(_, rest) =>
            balanced(rest, premises, conclusion)

meta define equations(laws : Seq[LawDesc]) : RuleVerdict !{} =
    case laws
        SeqNil =>
            return RulesHold
        SeqCons(LawDesc(name, _, variables, left, right), rest) =>
            let kept <- equal(variables, left, right)
            if kept then
                equations(rest)
            else
                return RuleFails(name, "its sides count differently")

meta define equal(variables : Seq[String], left : RuleTerm, right : RuleTerm) : Bool !{} =
    case variables
        SeqNil =>
            return true
        SeqCons(x, rest) =>
            let one <- count(x, left)
            let other <- count(x, right)
            let others <- equal(rest, left, right)
            return one == other && others

meta define total(x : String, terms : Seq[RuleTerm]) : Int !{} =
    case terms
        SeqNil =>
            return 0
        SeqCons(term, rest) =>
            let first <- count(x, term)
            let others <- total(x, rest)
            return first + others

meta define count(x : String, term : RuleTerm) : Int !{} =
    case term
        RuleVariable(y, _) =>
            if x == y then
                return 1
            else
                return 0
        RuleApply("hyp", SeqCons(a, SeqNil)) =>
            count(x, a)
        RuleApply("node", SeqCons(l, SeqCons(r, SeqNil))) =>
            let left <- count(x, l)
            let right <- count(x, r)
            return left + right
        RuleApply("proves", SeqCons(g, SeqCons(a, SeqNil))) =>
            let left <- count(x, g)
            let right <- count(x, a)
            return left - right
        RuleData(_, "Slash", SeqCons(_, SeqCons(a, SeqCons(b, SeqNil)))) =>
            let left <- count(x, a)
            let right <- count(x, b)
            return left - right
        _ =>
            return 0

"""

CORE = """deduction signature Core
    atoms formula, structure, nothing
    constructor hyp : Formula -> Item
    constructor node : Item, Item -> Item
    constructor proves : Item, Formula -> Item
    rule axiom : formula(hyp(A)) |- proves(hyp(A), A)
    rule over_right : proves(node(G, hyp(B)), A) |- proves(G, Slash(Rightward, A, B))
    rule over_left : proves(G, Slash(Rightward, A, B)), proves(D, B) |- proves(node(G, D), A)

"""

CONSERVING = """deduction signature Conserving
    extends Core
    static assert conserves(rules)

"""

THEORIES = """theory Structures
    sorts Structure
    operations
        fork : Structure, Structure -> Structure

theory Exchanging
    include Structures
    equations
        exchange : fork(x, y) = fork(y, x)

theory Associating
    include Structures
    equations
        associate : fork(fork(x, y), z) = fork(x, fork(y, z))

theory Padded
    include Structures
    operations
        empty : Structure
    equations
        padding : fork(empty, x) = x

view exchanging : Exchanging -> Core
    Structure => Item
    fork(x, y) => node(x, y)

view associating : Associating -> Core
    Structure => Item
    fork(x, y) => node(x, y)

view padded : Padded -> Core
    Structure => Item
    fork(x, y) => node(x, y)
    empty => nothing

"""

WEAKEN = "    rule weaken : proves(G, A), structure(D) |- proves(node(G, D), A)\n"
CONTRACT = "    rule contract : proves(node(G, G), A) |- proves(G, A)\n"
EXPAND = "    rule expand : proves(G, A) |- proves(node(G, G), A)\n"

PROGRAM = HEADER + FORMULAS + COUNT + CORE + CONSERVING


def _calculus(extends: str = "Conserving", rules: str = "") -> str:
    """A deduction extending signatures and stating rules of its own."""
    return (
        "deduction G[W = std.semiring.Boolean] : Domain -> Domain\n"
        f"    extends {extends}\n{rules}"
    )


def _refusal(source: str, *, code: str = "qiec-rule-assert") -> tuple[str, str, int]:
    """The message of a refused program, and the source line it is located at."""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    error = raised.value
    assert error.code == code, error
    assert error.line is not None
    return error.message, source.splitlines()[error.line - 1].strip(), error.line


def test_a_calculus_without_structural_rules_conserves() -> None:
    loads(PROGRAM + _calculus())


@pytest.mark.parametrize("rule", [WEAKEN, CONTRACT, EXPAND])
def test_a_structural_rule_is_refused_where_it_is_written(rule: str) -> None:
    message, line, _ = _refusal(PROGRAM + _calculus(rules=rule))
    assert line == rule.strip()
    name = rule.split()[1]
    assert message.startswith(
        f"rule {name!r} of deduction 'G' fails the static assertion "
        "conserves(rules) that deduction signature 'Conserving', which it "
        "extends, states: its conclusion does not count as its premises do"
    )


def test_a_rule_an_extending_signature_adds_is_seen() -> None:
    signature = "deduction signature Weakening\n    extends Conserving\n" + WEAKEN
    message, line, _ = _refusal(PROGRAM + signature + "\n" + _calculus("Weakening"))
    assert "rule 'weaken'" in message and line == WEAKEN.strip()
    # the signature beside the obligation, reached along another path
    signature = "deduction signature Weakening\n    extends Core\n" + WEAKEN
    message, line, _ = _refusal(
        PROGRAM + signature + "\n" + _calculus("Weakening, Conserving")
    )
    assert "rule 'weaken'" in message and line == WEAKEN.strip()


def test_only_an_extending_deduction_is_obliged() -> None:
    loads(PROGRAM + _calculus("Core", WEAKEN))
    # a signature no deduction extends has no composed rule set
    loads(PROGRAM + "deduction signature Loose\n    extends Conserving\n" + WEAKEN)


def test_a_deduction_states_an_assertion_of_its_own_rules() -> None:
    own = WEAKEN + "    static assert conserves(rules)\n"
    message, line, _ = _refusal(PROGRAM + _calculus("Core", own))
    assert "conserves(rules) that it states:" in message and line == WEAKEN.strip()


def test_each_instance_of_a_schema_is_a_rule() -> None:
    schema = (
        "    constructor level : Nat -> Item\n"
        "    rule lift[n : Nat] : level(n), proves(G, A) |- proves({}, A)\n"
        "    rules lift[n <= 1]\n"
    )
    loads(PROGRAM + _calculus(rules=schema.format("G")))
    message, line, _ = _refusal(PROGRAM + _calculus(rules=schema.format("node(G, G)")))
    assert "rule 'lift" in message and line.startswith("rule lift[n : Nat]")


@pytest.mark.parametrize("view", ["exchanging", "associating", "padded"])
def test_a_law_that_keeps_the_count_passes_the_same_test(view: str) -> None:
    loads(PROGRAM + THEORIES + _calculus(f"Conserving, {view}"))


def test_a_law_that_breaks_the_property_is_named_at_the_assertion() -> None:
    first = COUNT.replace(
        'RuleApply("node", SeqCons(l, SeqCons(r, SeqNil))) =>',
        'RuleApply("node", SeqCons(l, SeqCons(RuleVariable(_, _), SeqNil))) =>\n'
        "            count(x, l)\n"
        '        RuleApply("node", SeqCons(l, SeqCons(r, SeqNil))) =>',
    )
    program = HEADER + FORMULAS + first + CORE + CONSERVING + THEORIES
    message, line, _ = _refusal(program + _calculus("Conserving, exchanging"))
    assert "rule 'exchange'" in message
    assert "its sides count differently" in message
    assert line == "static assert conserves(rules)"


def test_the_predicate_is_total_and_pure() -> None:
    # it stops, but no argument of its recursion is part of another
    counting = """meta define conserves(calculus : RuleSet) : RuleVerdict !{} =
    down(3)

meta define down(n : Int) : RuleVerdict !{} =
    if n <= 0 then
        return RulesHold
    else
        down(n - 1)

"""
    message, line, _ = _refusal(
        HEADER + FORMULAS + counting + CORE + CONSERVING + _calculus()
    )
    assert "about the rules of 'G' must be total" in message
    assert line == "static assert conserves(rules)"
    refusing = """meta define conserves(calculus : RuleSet) : RuleVerdict !{refusal} =
    perform refusal.abort[RuleVerdict]("no")

"""
    with pytest.raises(QiecDiagnosticError):
        loads(HEADER + FORMULAS + refusing + CORE + CONSERVING + _calculus())


def test_the_condition_is_a_verdict() -> None:
    signature = CONSERVING.replace("conserves(rules)", "true")
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(HEADER + FORMULAS + CORE + signature + _calculus())
    assert "RuleVerdict" in raised.value.message


def test_an_importer_is_obliged_without_importing_the_predicate() -> None:
    declarations = (FORMULAS + COUNT + CORE + CONSERVING).split("\n\n")
    modules = {
        "calculi": "import std.semiring\n\n"
        + "\n\n".join(
            "export " + text if text.startswith(("family", "deduction")) else text
            for text in declarations
        )
    }
    program = "import std.semiring\nimport calculi as C\n\nobject Domain : FinSet 1\n\n"
    loads(program + _calculus("C.Conserving"), modules=modules)
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(program + _calculus("C.Conserving", WEAKEN), modules=modules)
    assert raised.value.code == "qiec-rule-assert"
    assert "rule 'weaken'" in raised.value.message


def test_run_time_code_cannot_name_the_predicate() -> None:
    called = """
define asked(x : RuleSet) : RuleVerdict !{} =
    conserves(x)
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(PROGRAM + _calculus() + called)
    assert raised.value.code == "qiec-phase"


def test_generic_code_takes_only_an_obliged_calculus() -> None:
    generic = """
define asked(module K : Deduction[W = std.semiring.Boolean] extends Conserving) : K.WitnessResult !{} =
    K.Certificate.search(K.weighted_nil, K.nothing, 10, 100, K.SearchOrder.Earliest)

define used() : Bool !{} =
    let found <- asked(G)
    return true
"""
    loads(PROGRAM + _calculus() + generic)
    with pytest.raises(
        Exception, match="does not extend deduction signature Conserving"
    ):
        loads(PROGRAM + _calculus("Core") + generic)


def test_the_assertion_prints_as_written() -> None:
    source = PROGRAM + _calculus(
        "Core", "    #! Why it holds.\n    static assert conserves(rules)\n"
    )
    module = parse(source)
    printed = module_to_source(module)
    assert "    static assert conserves(rules)\n" in printed
    assert "    #! Why it holds.\n    static assert" in printed
    assert module_to_source(parse(printed)) == printed


def _written(universe: MetaUniverse, value: HeldValue) -> str:
    """A reflected value as text, a ``Seq`` in brackets."""
    if isinstance(value, str):
        return value
    if isinstance(value, torch.Tensor):
        return str(int(value.item()))
    name = universe.name_of(value)
    if name in ("SeqNil", "SeqCons"):
        items = universe.read_seq(value)
        return "[" + ", ".join(_written(universe, item) for item in items) + "]"
    assert isinstance(value, RuntimeConstructor)
    fields = ", ".join(_written(universe, item) for item in value.fields)
    return f"{name}({fields})"


def _reflected(source: str) -> tuple[list[str], list[str], list[str]]:
    """The rules, laws and operations of a program's one deduction, as text."""
    module = compose_deductions(parse(source))
    (deduction,) = (s for s in module.statements if isinstance(s, DeductionDecl))
    universe = MetaUniverse(checked_library())
    computations = {
        s.name: s for s in module.statements if isinstance(s, QiecComputationDecl)
    }
    value, _ = reflect_rules(universe, deduction, computations)
    rules, laws, operations = (
        [_written(universe, item) for item in universe.read_seq(field)]
        for field in universe.fields_of(value, "RuleSet", 3)
    )
    return rules, laws, operations


def test_the_rule_set_quotes_what_the_deduction_presents() -> None:
    rules = """    constructor at : Nat, Int, String -> Item
    rule step : at(I, K, S) |- at(I + 1, K, "end") when K > 2 #[learnable]
    rule spend : at(3, 4, S) |- proves(nothing, Atom(S)) #[uses=limit]
"""
    quoted, laws, operations = _reflected(
        "object Domain : FinSet 1\n\n"
        + FORMULAS
        + CORE
        + THEORIES
        + "deduction G : Domain -> Domain\n    extends Core, padded\n"
        + rules
    )
    a, b, g, d, k, s = (f"RuleVariable({x}, [])" for x in "ABGDKS")
    slash = f"RuleData(Formula, Slash, [RuleData(Direction, Rightward, []), {a}, {b}])"
    hyp = "RuleApply(hyp, [{}])".format
    node = "RuleApply(node, [{}, {}])".format
    proves = "RuleApply(proves, [{}, {}])".format
    formula = "BindIndex({}, SortNamed(Formula))".format
    item = "BindIndex({}, SortNamed(Item))".format
    nothing = "RuleApply(nothing, [])"
    integer = "BindIndex(K, SortNamed(Int))"
    text = "BindIndex(S, SortNamed(String))"
    assert quoted == [
        f"RuleDesc(axiom, Core, [{formula('A')}], "
        f"[RuleApply(formula, [{hyp(a)}])], {proves(hyp(a), a)}, [], RuleUnitWeight())",
        f"RuleDesc(over_right, Core, [{item('G')}, {formula('B')}, {formula('A')}], "
        f"[{proves(node(g, hyp(b)), a)}], {proves(g, slash)}, [], RuleUnitWeight())",
        f"RuleDesc(over_left, Core, [{item('G')}, {formula('A')}, {formula('B')}, "
        f"{item('D')}], [{proves(g, slash)}, {proves(d, b)}], "
        f"{proves(node(g, d), a)}, [], RuleUnitWeight())",
        f"RuleDesc(step, G, [BindIndex(I, SortNat()), {integer}, {text}], "
        f"[RuleApply(at, [RuleVariable(I, []), {k}, {s}])], "
        f"RuleApply(at, [RuleOffset(I, 1), {k}, RuleText(end)]), "
        "[RuleGuard(G.when_step, [I, K, S])], RuleLearnedWeight(step))",
        f"RuleDesc(spend, G, [{text}], "
        f"[RuleApply(at, [RuleNumber(3), RuleNumber(4), {s}])], "
        f"{proves(nothing, f'RuleData(Formula, Atom, [{s}])')}, "
        "[RuleSpends(limit)], RuleUnitWeight())",
    ]
    # a law's variables are renamed apart from the deduction's atoms
    x = laws[0].partition("[")[2].partition("]")[0]
    var = f"RuleVariable({x}, [])"
    assert laws == [f"LawDesc(padding, Padded, [{x}], {node(nothing, var)}, {var})"]
    one, two = operations[0].partition("[")[2].partition("]")[0].split(", ")
    assert one != two
    image = node(f"RuleVariable({one}, [])", f"RuleVariable({two}, [])")
    assert operations == [
        f"OperationDesc(fork, Structures, [{one}, {two}], {image})",
        f"OperationDesc(empty, Padded, [], {nothing})",
    ]


def test_the_rule_set_states_what_a_conclusion_computes() -> None:
    """The value is a variable, related to the variables it is computed from."""
    (step,), _, _ = _reflected("""object Domain : FinSet 1

define next(k : Int) : Int !{} =
    return k + 1

deduction G : Domain -> Domain
    constructor at : Nat, Int, String -> Item
    rule step : at(I, K, S), at(J, K, S) |- at(I + J, next(K), S)
""")
    position, integer = "RuleVariable(__value0, [])", "RuleVariable(__value1, [])"
    assert f"RuleApply(at, [{position}, {integer}, RuleVariable(S, [])])" in step
    assert (
        "[RuleComputed(G.value_step_0, __value0, [I, J]), "
        "RuleComputed(G.value_step_1, __value1, [K])]"
    ) in step
    assert "BindIndex(__value0, SortNat())" in step
    assert "BindIndex(__value1, SortNamed(Int))" in step


COMPUTING = PROGRAM.replace(
    CORE,
    """define turned(a : Formula) : Formula !{} =
    case a
        Slash(d, x, y) =>
            return Slash(d, y, x)
        _ =>
            return a

"""
    + CORE,
)


def test_a_formula_a_conclusion_computes_is_counted() -> None:
    """Its variable is no premise's, so a count of the premises misses it."""
    forge = "    rule forge : formula(hyp(B)) |- proves(nothing, {})\n"
    loads(COMPUTING + _calculus(rules=forge.format('Atom("a")')))
    rule = forge.format("turned(B)")
    message, line, _ = _refusal(COMPUTING + _calculus(rules=rule))
    assert line == rule.strip()
    assert "its conclusion does not count as its premises do" in message


def test_a_number_a_conclusion_computes_is_not_counted() -> None:
    loads(
        COMPUTING
        + _calculus(
            rules="    constructor level : Nat -> Item\n"
            "    rule climb : level(M), level(N) |- level(M + N)\n"
        )
    )


BINDING = """object Domain : FinSet 1

syntax Logic
    sorts
        Individual : object
        Formula : object
    constructors
        Pred : Individual, Individual -> Formula
        All : (x : Individual).Formula -> Formula

deduction G : Domain -> Domain
    atoms done
    constructor goal : Nat, Logic.Formula -> Item
    constructor term : Logic.Individual -> Item
    rule left[T : Logic.Individual[N]] : goal(N, All(x. A[x])), term(T) |- goal(N, A[T])
    rule vacuous : goal(N, All(x. B)) |- goal(N, B)
    rule nested : goal(N, All(x. All(y. C[y, x]))) |- goal(N, All(x. All(y. C[x, y])))
    rule closed : goal(N, All(x. All(y. Pred(y, x)))) |- done
"""


def test_a_scope_and_an_instantiation_keep_their_variables() -> None:
    left, vacuous, nested, closed = _reflected(BINDING)[0]
    individual = "BindIndex(T, SortNamed(Logic.Individual))"
    assert individual in left and "[RuleScoped(T, N, Logic.Individual)]" in left
    assert "All, [RuleVariable(A, [RuleBound(0)])]" in left
    assert "RuleVariable(A, [RuleVariable(T, [])])" in left
    # a body that does not mention the scope's variable is told apart
    assert "All, [RuleVariable(B, [])]" in vacuous
    swapped, _, straight = nested.partition("RuleApply(goal, ")[2].partition(
        "RuleApply(goal, "
    )
    assert "RuleVariable(C, [RuleBound(0), RuleBound(1)])" in swapped
    assert "RuleVariable(C, [RuleBound(1), RuleBound(0)])" in straight
    assert "Pred, [RuleBound(0), RuleBound(1)]" in closed
