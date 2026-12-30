"""The size-change totality check.

A computation is proved total when it is pure, every computation it reaches
has a known body, and every cycle of calls decreases some argument in the
structural order. The check is sound and incomplete: these tests pin what
it accepts and what it refuses, and that a decrease hidden behind a body it
cannot see is never counted.
"""

import pytest

from quivers.dsl import loads
from quivers.qiec.elimination import eliminate
from quivers.qiec.module import NamedComputation
from quivers.qiec.totality import TotalityError, prove_total

CATEGORY = """import std.data as D

family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Forward : Category, Category -> Category
    constructor Backward : Category, Category -> Category
"""

TREE = """
family Tree : Type deriving (Eq)
    constructor Leaf : Tree
    constructor Node : Tree, Tree -> Tree

family Nat : Type deriving (Eq)
    constructor Zero : Nat
    constructor Succ : Nat -> Nat
"""

TARGET = """
define unslash(c : Category) : D.Option[Category * Category] !{} =
    case c
        Forward(x, y) =>
            return D.Some((x, y))
        Backward(x, y) =>
            return D.Some((x, y))
        Atom(_) =>
            return D.None

define target(c : Category) : Category !{} =
    let parts <- unslash(c)
    case parts
        D.None =>
            return c
        D.Some((result, _)) =>
            target(result)
"""


def _computations(source: str) -> dict[str, NamedComputation]:
    """The checked computations of a module, by local name.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    dict of str to NamedComputation
        Each computation, by the name after its module prefix.
    """
    core = loads(source).qiec
    return {item.name.rsplit(".", 1)[-1]: item for item in core.computations}


def _prove(source: str, name: str, abstract: tuple[str, ...] = ()) -> None:
    """Prove one computation of a module total.

    Parameters
    ----------
    source : str
        The module.
    name : str
        The computation.
    abstract : tuple of str
        Computations taken as abstract, whose bodies the check may not read.
    """
    computations = _computations(source)
    prove_total(
        [computations[name]],
        {item.id: item for item in computations.values()},
        frozenset(computations[item].id for item in abstract),
    )


ACCEPTED = {
    "through-a-helper": (CATEGORY + TARGET, "target"),
    "mutual": (
        TREE
        + """
define even(n : Nat) : Bool !{} =
    case n
        Zero =>
            return true
        Succ(m) =>
            odd(m)

define odd(n : Nat) : Bool !{} =
    case n
        Zero =>
            return false
        Succ(m) =>
            even(m)
""",
        "even",
    ),
    "swapped-arguments": (
        TREE
        + """
define swap(x : Tree, y : Tree) : Bool !{} =
    case x
        Leaf =>
            return true
        Node(l, r) =>
            swap(y, l)
""",
        "swap",
    ),
    "not-recursive": (CATEGORY + TARGET, "unslash"),
    "a-known-injection-selects-its-summand": (
        TREE
        + """
define pick(t : Tree) : Bool !{} =
    case t
        Leaf =>
            return true
        Node(l, r) =>
            let s : Tree + Tree = inj[0](l)
            case s
                inj[0](a) =>
                    pick(a)
                inj[1](b) =>
                    pick(Node(b, b))
""",
        "pick",
    ),
    "through-a-sum": (
        TREE
        + """
define walk_sum(s : Tree + Tree) : Bool !{} =
    case s
        inj[0](a) =>
            walk_tree(a)
        inj[1](b) =>
            walk_tree(b)

define walk_tree(t : Tree) : Bool !{} =
    case t
        Leaf =>
            return true
        Node(l, r) =>
            walk_sum(inj[1](l))
""",
        "walk_tree",
    ),
    "a-component-of-a-tuple": (
        TREE
        + """
define walk(p : Tree * Int) : Int !{} =
    let (t, n) = p
    case t
        Leaf =>
            return n
        Node(l, r) =>
            walk((l, n + 1))
""",
        "walk",
    ),
    "a-component-of-a-nested-tuple": (
        TREE
        + """
define walk(p : Int * (Bool * Tree)) : Int !{} =
    let (n, rest) = p
    let (flag, t) = rest
    case t
        Leaf =>
            return n
        Node(l, r) =>
            walk((n + 1, (flag, r)))
""",
        "walk",
    ),
    "a-tuple-passed-whole-before-it-is-read": (
        TREE
        + """
define read(p : Tree * Int) : Int !{} =
    let (t, n) = p
    case t
        Leaf =>
            return n
        Node(l, r) =>
            walk((l, n))

define walk(p : Tree * Int) : Int !{} =
    read(p)
""",
        "walk",
    ),
    "a-component-of-a-tuple-in-a-field": (
        """import std.data as D

family Chain : Type
    constructor Stop : Chain
    constructor More : D.Option[Chain * Int] -> Chain

define walk(c : Chain) : Int !{} =
    case c
        Stop =>
            return 0
        More(held) =>
            case held
                D.None =>
                    return 1
                D.Some(q) =>
                    let (rest, n) = q
                    walk(rest)
""",
        "walk",
    ),
}


@pytest.mark.parametrize(("source", "name"), ACCEPTED.values(), ids=list(ACCEPTED))
def test_a_decreasing_computation_is_proved_total(source: str, name: str):
    _prove(source, name)


REFUSED = {
    "no-decrease": (
        CATEGORY
        + """
define spin(c : Category) : Bool !{} =
    spin(c)
""",
        "spin",
        "calls 'spin' in a cycle with no decrease (spin -> spin)",
    ),
    "grows-one-shrinks-another": (
        TREE
        + """
define grow(x : Tree, y : Tree) : Bool !{} =
    case x
        Leaf =>
            return true
        Node(l, r) =>
            grow(Node(y, y), l)
""",
        "grow",
        "in a cycle with no decrease (grow -> grow -> grow)",
    ),
    "a-cycle-the-caller-reaches": (
        TREE
        + """
define loop(t : Tree) : Bool !{} =
    loop(t)

define outer(t : Tree) : Bool !{} =
    loop(t)
""",
        "outer",
        "calls 'loop' in a cycle with no decrease (loop -> loop)",
    ),
    "a-tuple-rebuilt-from-its-components": (
        TREE
        + """
define walk(p : Tree * Int) : Int !{} =
    let (t, n) = p
    if n == 0 then
        return 0
    else
        walk((t, n))
""",
        "walk",
        "calls 'walk' in a cycle with no decrease (walk -> walk)",
    ),
    "a-nested-tuple-rebuilt-in-another-order": (
        TREE
        + """
define walk(p : Tree * (Tree * Int)) : Int !{} =
    let (t, rest) = p
    let (u, n) = rest
    if n == 0 then
        return 0
    else
        walk((u, (t, n)))
""",
        "walk",
        "calls 'walk' in a cycle with no decrease (walk -> walk -> walk)",
    ),
    "one-component-shrinks-and-the-other-grows": (
        TREE
        + """
define walk(p : Tree * Tree) : Bool !{} =
    let (x, y) = p
    case x
        Leaf =>
            return true
        Node(l, r) =>
            walk((Node(y, y), l))
""",
        "walk",
        "in a cycle with no decrease (walk -> walk -> walk)",
    ),
}


@pytest.mark.parametrize(
    ("source", "name", "message"), REFUSED.values(), ids=list(REFUSED)
)
def test_a_cycle_without_decrease_is_refused(source: str, name: str, message: str):
    with pytest.raises(TotalityError) as refusal:
        _prove(source, name)
    assert message in str(refusal.value)


PEEL = (
    TREE
    + """
define peel(t : Tree) : Tree !{} =
    return t

define walk(t : Tree) : Bool !{} =
    let u <- peel(t)
    case u
        Leaf =>
            return true
        Node(l, r) =>
            walk(l)
"""
)


def test_a_decrease_behind_an_abstract_computation_is_not_counted():
    _prove(PEEL, "walk")
    with pytest.raises(TotalityError) as refusal:
        _prove(PEEL, "walk", abstract=("peel",))
    assert "in a cycle with no decrease (walk -> walk)" in str(refusal.value)


def test_an_effectful_computation_is_not_total():
    source = """
effect Ask
    ask : String -> Bool

instance asking : Ask

define asked(rule : String) : Bool !{asking} =
    let answer <- perform asking.ask(rule)
    return answer
"""
    with pytest.raises(TotalityError) as refusal:
        _prove(source, "asked")
    assert "'asked' performs effects, and a total computation is pure" in str(
        refusal.value
    )


WRAPPED = """
family Wrapped : Type
    constructor Wrap : (Wrapped -> Int !{}) -> Wrapped

define app(w : Wrapped, d : Wrapped) : Int !{} =
    case w
        Wrap(f) =>
            f(d)

define constant(n : Int) : Int !{} =
    app(Wrap(same), Wrap(same))
where
    define same(d : Wrapped) : Int !{} =
        return n + 1
"""

KNOT = (
    WRAPPED
    + """
define knot(n : Int) : Int !{} =
    app(Wrap(itself), Wrap(itself))
where
    define itself(d : Wrapped) : Int !{} =
        app(d, d)
"""
)


def _prove_first_order(source: str, name: str) -> None:
    """Prove one computation total in the first-order form of its module.

    Parameters
    ----------
    source : str
        The module.
    name : str
        The computation's local name.
    """
    module = loads(source).qiec
    assert module is not None
    computations = eliminate(module).module.computations
    named = {item.name.rpartition(":")[2]: item for item in computations}
    prove_total((named[name],), {item.id: item for item in computations})


def test_a_family_that_holds_functions_of_itself_is_judged_by_its_calls():
    """No condition on the family: only the program that ties the knot is refused."""
    _prove_first_order(WRAPPED, "constant")
    with pytest.raises(TotalityError) as refusal:
        _prove_first_order(KNOT, "knot")
    assert "(__fn_itself_1 -> app -> __fn_itself_1)" in str(refusal.value)
