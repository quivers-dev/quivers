"""Function values in the computations a rule calls.

A rule computes with a computation that takes, builds and applies functions
when the size-change check proves it total in its first-order form, where a
function value is a constructor whose fields are the values it captures. A
fold into a function, which carries an accumulator through a value, is then
proved by the descent from a function to the functions it captured. These
tests pin such folds in both places a rule computes and outside a rule, and
that a knot tied through a function value, a constructor's field or a
parameter is refused with the cycle.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

HEADER = """import std.semiring

object Domain : FinSet 1

family Path : Type deriving (Eq, Show)
    constructor End : Path
    constructor Down : Path -> Path

deriving (Fold) for Path

family Tree : Type deriving (Eq, Show)
    constructor Leaf : Int -> Tree
    constructor Node : Tree, Tree -> Tree

deriving (Fold) for Tree
"""

#: The length of a path counted from its start, by a fold into a function of
#: the count so far; each step calls a helper of two arguments.
DEPTH = """
define depth(p : Path, start : Int) : Int !{} =
    let count <- Path.fold[Int -> Int !{}](stop, deeper, p)
    count(start)
where
    define stop(nothing : Unit) : Int -> Int !{} =
        return i -> i
    define deeper(rest : Int -> Int !{}) : Int -> Int !{} =
        return i -> counted(i, rest)
    define counted(i : Int, rest : Int -> Int !{}) : Int !{} =
        rest(i + 1)
"""

#: The leaves of a tree read as decimal digits from left to right.
DIGITS = """
define digits(t : Tree, start : Int) : Int !{} =
    let read <- Tree.fold[Int -> Int !{}](leaf, node, t)
    read(start)
where
    define leaf(n : Int) : Int -> Int !{} =
        return i -> 10 * i + n
    define node(left : Int -> Int !{}, right : Int -> Int !{}) : Int -> Int !{} =
        return i -> both(i, left, right)
    define both(i : Int, left : Int -> Int !{}, right : Int -> Int !{}) : Int !{} =
        let j <- left(i)
        right(j)
"""

#: The leftmost leaf of a tree plus its depth, by a computation whose one
#: parameter is a record: a named one, and one written by its fields.
SPINE = """
define spine(p : STATE) : Int !{} =
    case p.tree
        Leaf(n) =>
            return n + p.count
        Node(l, r) =>
            spine({tree = l, count = p.count + 1})

define leftmost(t : Tree) : Int !{} =
    spine({tree = t, count = 0})
"""

FIELDS = "{tree : Tree, count : Int}"

#: Whether a deduction ``D`` derives a goal from one fact, with the found
#: certificate checked, and whether its closure holds the goal.
QUERIES = """
define proves(fact : D.Item, goal : D.Item) : Bool !{} =
    let facts = D.weighted_cons(fact, true, D.weighted_nil)
    let found <- D.Certificate.search(facts, goal, 20, 2000, D.SearchOrder.Earliest)
    case found
        D.WitnessResult.Proved(proof) =>
            let checked <- D.Certificate.check(facts, goal, proof)
            case checked
                D.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

define holds(rows : D.WeightedItems, goal : D.Item) : Bool !{} =
    case rows
        D.weighted_nil =>
            return false
        D.weighted_cons(item, weight, tail) =>
            if item == goal then
                return weight
            else
                holds(tail, goal)

define closes(fact : D.Item, goal : D.Item) : Bool !{} =
    let rows <- D.closure(D.weighted_cons(fact, true, D.weighted_nil))
    holds(rows, goal)
"""

LEFT = "Node(Node(Leaf(1), Leaf(2)), Leaf(3))"
RIGHT = "Node(Leaf(1), Node(Leaf(2), Leaf(4)))"

#: The declarations, the call at a matched value ``P``, the type of ``P``, and
#: a value with its result beside a value with another result.
COMPUTED = {
    "a-fold-over-a-chain": (
        DEPTH,
        "depth(P, 0)",
        "Path",
        ("Down(Down(End))", 2),
        ("Down(End)", 1),
    ),
    "a-fold-over-two-branches": (
        DIGITS,
        "digits(P, 0)",
        "Tree",
        (LEFT, 123),
        (RIGHT, 124),
    ),
    "a-named-record": (
        f"\nrecord State {FIELDS}\n" + SPINE.replace("STATE", "State"),
        "leftmost(P)",
        "Tree",
        (LEFT, 3),
        (RIGHT, 2),
    ),
    "a-record-by-its-fields": (
        SPINE.replace("STATE", FIELDS),
        "leftmost(P)",
        "Tree",
        (LEFT, 3),
        (RIGHT, 2),
    ),
}


def _outcomes(text: str) -> dict[str, str]:
    """Each QVR test's outcome in a source, by title."""
    flat = interpret_source(text, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def _deduction(slot: str, rule: str) -> str:
    """A deduction with one rule, from a matched value to what it computes."""
    return (
        "\ndeduction D[W = std.semiring.Boolean] : Domain -> Domain\n"
        f"    constructor have : {slot} -> Item\n"
        "    constructor done : Int -> Item\n"
        f"    rule close : have(P) |- {rule}\n"
    )


@pytest.mark.parametrize("computed", COMPUTED)
def test_a_conclusion_computes_through_function_values(computed: str) -> None:
    """The computed result is derived, and another result is not."""
    definitions, call, slot, (value, result), _ = COMPUTED[computed]
    source = HEADER + definitions + _deduction(slot, f"done({call})") + QUERIES
    for title, ask in (("search", "proves"), ("closure", "closes")):
        source += (
            f'\ntest "{title}" =\n'
            f"    expect {ask}(D.have({value}), D.done({result}))\n"
            f"    expect not {ask}(D.have({value}), D.done({result + 1}))\n"
        )
    assert _outcomes(source) == {"search": "passed", "closure": "passed"}


@pytest.mark.parametrize("computed", COMPUTED)
def test_a_guard_computes_through_function_values(computed: str) -> None:
    """The rule fires at the value with the result, and not at the other."""
    definitions, call, slot, (value, result), (other, _) = COMPUTED[computed]
    rule = f"done(0) when {call} == {result}"
    source = HEADER + definitions + _deduction(slot, rule) + QUERIES
    for title, ask in (("search", "proves"), ("closure", "closes")):
        source += (
            f'\ntest "{title}" =\n'
            f"    expect {ask}(D.have({value}), D.done(0))\n"
            f"    expect not {ask}(D.have({other}), D.done(0))\n"
        )
    assert _outcomes(source) == {"search": "passed", "closure": "passed"}


@pytest.mark.parametrize("computed", COMPUTED)
def test_the_computation_has_the_same_results_outside_a_rule(computed: str) -> None:
    """A test calls the computation at both values."""
    definitions, call, _, *cases = COMPUTED[computed]
    source = HEADER + definitions + '\ntest "called" =\n'
    for value, result in cases:
        source += f"    expect {call.replace('P', value)} == {result}\n"
    assert _outcomes(source) == {"called": "passed"}


#: A family with a constructor that takes a function of the family itself.
WRAPPED = """
family Wrapped : Type
    constructor Wrap : (Wrapped -> Int !{}) -> Wrapped

define app(w : Wrapped, d : Wrapped) : Int !{} =
    case w
        Wrap(f) =>
            f(d)
"""

APPLY = """
define apply(f : Int -> Int !{}, n : Int) : Int !{} =
    f(n)
"""

UNPROVED = (
    "[qiec-deduction-rule-guard] rule 'close' computes `run(P)`: computation "
    "'D.value_close_0' reaches a recursive computation that Quivers does not prove "
    "total by the size-change check: "
)

REFUSED = {
    "a-value-applied-to-itself-through-a-field": (
        WRAPPED
        + """
define run(n : Int) : Int !{} =
    app(Wrap(itself), Wrap(itself))
where
    define itself(d : Wrapped) : Int !{} =
        app(d, d)
""",
        UNPROVED + "calls 'itself' in a cycle with no decrease (app -> itself -> app)",
    ),
    "a-value-applied-to-itself-beside-a-captured-one": (
        WRAPPED
        + """
define run(n : Int) : Int !{} =
    app(Wrap(itself), Wrap(itself))
where
    define itself(d : Wrapped) : Int !{} =
        let rest <- app(d, d)
        return rest + n
""",
        UNPROVED + "calls 'itself' in a cycle with no decrease (app -> itself -> app)",
    ),
    "a-computation-passed-to-itself": (
        APPLY
        + """
define run(n : Int) : Int !{} =
    apply(run, n)
""",
        UNPROVED
        + "calls 'run' in a cycle with no decrease (apply -> run -> run -> apply)",
    ),
    "a-cycle-through-a-function-that-names-a-member": (
        APPLY
        + """
define run(n : Int) : Int !{} =
    apply(through, n)
where
    define through(i : Int) : Int !{} =
        other(i)

define other(n : Int) : Int !{} =
    run(n)
""",
        UNPROVED + "calls 'through' in a cycle with no decrease "
        "(apply -> through -> other -> run -> apply)",
    ),
    "a-parameter-that-performs-an-effect": (
        """
effect Ask
    ask : Int -> Int

instance asking : Ask

define apply(f : Int -> Int !{asking}, n : Int) : Int !{asking} =
    f(n)

define run(n : Int) : Int !{asking} =
    apply(asked, n)
where
    define asked(i : Int) : Int !{asking} =
        let answer <- perform asking.ask(i)
        return answer
""",
        "[qiec-row] computation body has effect row !{asking : Ask}, not declared row !{}",
    ),
}


@pytest.mark.parametrize("knot", REFUSED)
def test_a_knot_or_an_effect_through_a_function_value_is_refused(knot: str) -> None:
    """The refusal names the cycle, or the effect the function performs."""
    definitions, message = REFUSED[knot]
    with pytest.raises(QiecDiagnosticError) as refusal:
        loads(HEADER + definitions + _deduction("Int", "done(run(P))"))
    assert message in str(refusal.value)
