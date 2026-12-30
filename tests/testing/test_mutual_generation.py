"""Generated values of families that recurse through each other."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import random

from quivers._values import HeldValue
from quivers.dsl.modules import interpret_source
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.identifiers import ConstructorId
from quivers.qiec.numbers import NumberDomain
from quivers.testing.generators import Generator, generator_for
from quivers.testing.terms import RunSettings, TermEvaluator
from quivers.testing.runner import CheckedModule, TestResult, check_module, run_test

_SOURCE = """family Tree : Type deriving (Eq)
    constructor Leaf : Int -> Tree
    constructor Node : Forest -> Tree

family Forest : Type deriving (Eq)
    constructor One : Tree -> Forest
    constructor Both : Tree, Forest -> Forest

define leaf(t : Tree) : Bool !{} =
    case t
        Leaf(_) =>
            return true
        Node(_) =>
            return false

define single(f : Forest) : Bool !{} =
    case f
        One(_) =>
            return true
        Both(_, _) =>
            return false

family Endless : Type
    constructor More : Further -> Endless

family Further : Type
    constructor Back : Endless -> Further

property "a tree equals itself" forall (t : Tree) =
    expect Tree.eq(t, t)

property "every tree is a leaf" forall (t : Tree) =
    expect leaf(t)

property "every forest has one tree" forall (f : Forest) =
    expect single(f)

define sound(x : Endless) : Bool !{} =
    return true

property "an endless value exists" forall (x : Endless) =
    expect sound(x)
"""


def _results() -> dict[str, TestResult]:
    """The results of the module's properties by title."""
    checked = check_module(interpret_source(_SOURCE).module, "main.qvr")
    return {test.name: run_test(checked, test) for test in checked.parsed.tests}


def test_mutually_recursive_families_are_generated_and_shrunk() -> None:
    """Mutations caught: a family reached through another refused or unbounded."""
    results = _results()
    same = results["a tree equals itself"]
    assert (same.status, same.exhaustive) == ("passed", False), same.message
    # The smallest tree that is no leaf holds a forest, whose least value
    # holds a tree again.
    leaf = results["every tree is a leaf"]
    assert leaf.status == "failed", leaf.message
    assert leaf.counterexample == {"t": "Node(One(Leaf(0)))"}
    single = results["every forest has one tree"]
    assert single.status == "failed", single.message
    assert single.counterexample == {"f": "Both(Leaf(0), One(Leaf(0)))"}
    endless = results["an endless value exists"]
    assert endless.status == "error"
    assert "it has no finite value" in endless.message


_GROWING = """family Nest[A : Type] : Type
    constructor Stop : A -> Nest[A]
    constructor Grow : Nest[A * A] -> Nest[A]

define sound(x : Nest[Int]) : Bool !{} =
    return true

property "a nested value" forall (x : Nest[Int]) =
    expect sound(x)
"""


def test_a_family_that_holds_larger_instances_of_itself_is_refused() -> None:
    """An instance that holds a strictly larger instance of its own family.

    The predicate is on instances: some chain of constructor fields leads
    from an instance to one of the same family whose type arguments are
    larger. A family may be recursive without meeting it, as ``Turning`` is.
    Mutation caught: the larger instance passed over.
    """
    checked = check_module(interpret_source(_GROWING).module, "main.qvr")
    (test,) = checked.parsed.tests
    result = run_test(checked, test)
    assert result.status == "error"
    assert "family 'Nest' holds a larger instance of itself" in result.message
    assert "declare Nest__arbitrary" in result.message


_LISTS = """family List[A : Type] : Type
    constructor Nil : List[A]
    constructor Cons : A, List[A] -> List[A]

family Tree[A : Type] : Type
    constructor Node : A, List[Tree[A] * Tree[A]] -> Tree[A]

family Hold[A : Type] : Type
    constructor Held : A -> Hold[A]

family Wide[A : Type] : Type
    constructor Widened : Hold[(A * A) * (A * A)] -> Wide[A]

define seen(x : List[Tree[Bool]]) : Bool !{} =
    return true

define wide(x : Hold[Wide[Bool]]) : Bool !{} =
    return true

property "a list of trees of lists" forall (x : List[Tree[Bool]]) =
    expect seen(x)

property "a wide value" forall (x : Hold[Wide[Bool]]) =
    expect wide(x)
"""


def test_a_family_met_again_at_a_larger_argument_is_generated() -> None:
    """The instances are finitely many, since no cycle of arguments grows.

    ``List`` holds itself, but the wider list is the tree's, and ``Hold``
    does not hold itself at all.
    Mutation caught: any larger instance on a path refused.
    """
    checked = check_module(interpret_source(_LISTS).module, "main.qvr")
    results = {test.name: run_test(checked, test) for test in checked.parsed.tests}
    lists = results["a list of trees of lists"]
    assert (lists.status, lists.exhaustive) == ("passed", False), lists.message
    wide = results["a wide value"]
    assert (wide.status, wide.exhaustive) == ("passed", True), wide.message


_COUNTING = """family Count[n : Nat] : Type
    constructor End : Count[n]
    constructor Up : Count[n + 1] -> Count[n]

define sound(x : Count[0]) : Bool !{} =
    return true

property "a counted value" forall (x : Count[0]) =
    expect sound(x)
"""


def test_a_family_that_holds_itself_at_larger_indices_is_refused() -> None:
    """A size that grows makes the instances infinitely many too."""
    checked = check_module(interpret_source(_COUNTING).module, "main.qvr")
    (test,) = checked.parsed.tests
    result = run_test(checked, test)
    assert result.status == "error"
    assert "family 'Count' holds a larger instance of itself" in result.message


_TURNING = """family Turning[A : Type, B : Type] : Type
    constructor Halt : A -> Turning[A, B]
    constructor Turn : Turning[B, A] -> Turning[A, B]

define sound(x : Turning[Int, Bool]) : Bool !{} =
    return true

property "a turning value" forall (x : Turning[Int, Bool]) =
    expect sound(x)
"""


def test_a_family_that_exchanges_its_arguments_is_generated() -> None:
    """Mutation caught: refusal of any other instance of the same family."""
    checked = check_module(interpret_source(_TURNING).module, "main.qvr")
    (test,) = checked.parsed.tests
    result = run_test(checked, test)
    assert result.status == "passed", result.message


_GROUP = """family Tree : Type
    constructor Leaf : Int -> Tree
    constructor Node : Forest -> Tree

family Forest : Type
    constructor One : Tree -> Forest
    constructor Both : Tree, Forest -> Forest
    constructor Marked : Mark, Tree * Tree -> Forest

family Mark : Type
    constructor Plain : Mark
    constructor Over : Forest -> Mark

define sound(t : Tree) : Bool !{} =
    return true

property "a tree" forall (t : Tree) =
    expect sound(t)
"""


class _Widest(random.Random):
    """A source that always takes the last choice, the widest constructor here."""

    def choice[T](self, seq: Sequence[T]) -> T:
        """The last of the choices."""
        return seq[-1]


def _built(value: HeldValue) -> Iterator[RuntimeConstructor]:
    """Every data value in a value, itself included, outermost first."""
    if isinstance(value, tuple):
        for item in value:
            yield from _built(item)
    elif isinstance(value, RuntimeConstructor):
        yield value
        for field in value.fields:
            yield from _built(field)


def _group() -> tuple[CheckedModule, Generator]:
    """The checked group and the generator of its trees."""
    checked = check_module(interpret_source(_GROUP).module, "main.qvr")
    (test,) = checked.parsed.tests
    evaluator = TermEvaluator(
        checked.checked,
        RunSettings(numbers=NumberDomain.exact(), fuel=1000, seed=0),
        syntax=checked.parsed,
        file_path=checked.path,
    )
    (tree,) = checked.binder_types(test)
    return checked, generator_for(tree, evaluator)


def test_a_drawn_value_of_a_group_is_bounded_and_reaches_every_constructor() -> None:
    """Mutations caught: a size not shared, and a member's constructor never drawn."""
    checked, generator = _group()
    assert generator.finite() is None
    source = random.Random(0)
    drawn: set[ConstructorId] = set()
    for size in range(24):
        values = [generator.sample(source, size) for _ in range(20)]
        for value in (*values, generator.sample(_Widest(0), size)):
            built = [item.constructor for item in _built(value)]
            # With no size left the least tree or mark has one constructor and
            # the least forest two. Otherwise a constructor shares the size
            # below its own among its fields, so by induction a tree or a mark
            # of size n has at most 4n + 1 and a forest at most 4n + 2.
            assert len(built) <= 4 * size + 1
            drawn.update(built)
    group = {"Tree", "Forest", "Mark"}
    declared = {
        constructor
        for family in checked.checked.families
        if family.name in group
        for constructor in family.constructors
    }
    assert len(declared) == 7
    assert drawn == declared


def test_a_value_shrinks_first_to_a_tree_inside_another_family() -> None:
    """Mutation caught: subterms sought in fields of the value's own type only."""
    _, generator = _group()
    value = generator.sample(_Widest(0), 12)
    assert isinstance(value, RuntimeConstructor)
    forest = value.fields[0]
    assert isinstance(forest, RuntimeConstructor)
    assert forest.result_type != value.result_type
    trees = [item for item in _built(forest) if item.result_type == value.result_type]
    assert next(generator.shrink(value)) is trees[0]
