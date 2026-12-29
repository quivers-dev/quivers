"""The normalizing builders of a syntax whose constructors other modules declare.

Under ``[strategy=nodewise]`` a syntax has one builder per constructor of each
of its sorts, named as source writes the constructor there. The three syntaxes
of this file extend one another across modules, and the same syntaxes are also
declared in one module. A term built node by node is compared with a normal
form worked by hand and with the reducer `reduced`, which states the four
rules as Python cases and uses none of the generated code.
"""

from __future__ import annotations

import itertools

import pytest

from quivers.dsl import loads
from quivers.dsl.modules import ModuleError
from quivers.program import Program
from quivers.qiec.names import split_module
from quivers.structural.signature import Term

MODES = """\
export syntax Modes
    sorts
        Mode : object
    constructors
        Plain : Mode
        Marked : Mode
        Flip : Mode -> Mode
    equations [strategy=nodewise]
        involution : Flip(Flip(M)) ~> M
"""

TREES = """\
export syntax Trees extends Modes
    sorts
        Tree : object
    constructors
        Empty : Tree
        Combine : Mode, Tree, Tree -> Tree
    equations [strategy=nodewise]
        left_identity : Combine(Plain, Empty, X) ~> X
        right_identity : Combine(Plain, X, Empty) ~> X
"""

NOTES = """\
syntax Notes extends Trees
    sorts
        Note : object
    constructors
        Wrap : Tree -> Note
        Under : Mode, Note -> Note
    equations [strategy=nodewise]
        plain : Under(Plain, N) ~> N
"""

SORTS = {
    "Plain": "Mode",
    "Marked": "Mode",
    "Flip": "Mode",
    "Empty": "Tree",
    "Combine": "Tree",
    "Wrap": "Note",
    "Under": "Note",
}
"""Each constructor's sort, by the name source writes."""


def apart() -> Program:
    """Compile the three syntaxes, each in a module of its own.

    Returns
    -------
    Program
        The program whose root declares ``Notes``.
    """
    return loads(
        "import trees as T\n\n" + NOTES.replace("extends Trees", "extends T.Trees"),
        modules={
            "modes": MODES,
            "trees": "import modes as M\n\n"
            + TREES.replace("extends Modes", "extends M.Modes"),
        },
    )


def together() -> Program:
    """Compile the three syntaxes in one module.

    Returns
    -------
    Program
        The program.
    """
    return loads("\n".join((MODES, TREES, NOTES)).replace("export ", ""))


@pytest.fixture(scope="module", params=[apart, together], ids=["apart", "together"])
def program(request: pytest.FixtureRequest) -> Program:
    """The syntaxes in three modules, and in one.

    Parameters
    ----------
    request : pytest.FixtureRequest
        The request, whose parameter compiles the program.

    Returns
    -------
    Program
        The program.
    """
    return request.param()


def node(name: str, *args: Term) -> Term:
    """A node under the name source writes.

    Parameters
    ----------
    name : str
        The constructor.
    *args : Term
        Its arguments.

    Returns
    -------
    Term
        The node.
    """
    return Term(op=name, args=args)


def named(term: Term, program: Program) -> Term:
    """A term with each constructor under its flat name in ``Notes``.

    Parameters
    ----------
    term : Term
        A term under the names source writes.
    program : Program
        The program.

    Returns
    -------
    Term
        The term of the program's signature.
    """
    flat = {
        split_module(item.name)[1]: item.name
        for item in program.syntaxes["Notes"].constructors_t
    }

    def visit(part: Term) -> Term:
        return Term(
            op=flat[part.op],
            args=tuple(visit(item) for item in part.args if isinstance(item, Term)),
        )

    return visit(term)


def built(term: Term, program: Program) -> Term:
    """Build a term from its leaves up with the generated builders.

    Parameters
    ----------
    term : Term
        A term under the names source writes.
    program : Program
        The program.

    Returns
    -------
    Term
        What the builder of the root returns, under the program's names.
    """
    fields = [built(item, program) for item in term.args if isinstance(item, Term)]
    value = program.run(f"Notes.{SORTS[term.op]}.build.{term.op}", *fields).value
    assert isinstance(value, Term)
    return value


def reduced(term: Term) -> Term:
    """The normal form of a term, by the four rules read as Python cases.

    Parameters
    ----------
    term : Term
        A term under the names source writes.

    Returns
    -------
    Term
        Its normal form.
    """
    args = tuple(reduced(item) for item in term.args if isinstance(item, Term))
    match term.op, args:
        case "Flip", (Term(op="Flip", args=(Term() as inner,)),):
            return inner
        case "Combine", (Term(op="Plain"), Term(op="Empty"), right):
            return right
        case "Combine", (Term(op="Plain"), left, Term(op="Empty")):
            return left
        case "Under", (Term(op="Plain"), note):
            return note
    return Term(op=term.op, args=args)


PLAIN, MARKED, EMPTY = node("Plain"), node("Marked"), node("Empty")


def samples() -> list[Term]:
    """Every note of a small shape over a few modes and trees.

    Returns
    -------
    list of Term
        The notes, most of them with redexes of several rules.
    """
    modes = [PLAIN, MARKED, node("Flip", node("Flip", PLAIN)), node("Flip", MARKED)]
    pairs = [
        node("Combine", mode, EMPTY, right)
        for mode in modes
        for right in (EMPTY, node("Combine", MARKED, EMPTY, EMPTY))
    ]
    trees = [
        EMPTY,
        *(node("Combine", mode, tree, EMPTY) for mode in modes for tree in pairs),
    ]
    return [
        node("Under", mode, node("Wrap", tree))
        for mode, tree in itertools.product(modes, trees)
    ]


def test_every_constructor_of_a_sort_has_a_builder_there(program: Program) -> None:
    """The builders of inherited constructors are under the extending syntax."""
    assert program.qiec is not None
    found = {
        item.name
        for item in program.qiec.computations
        if item.name.startswith("Notes.") and ".build." in item.name
    }
    assert found == {f"Notes.{sort}.build.{name}" for name, sort in SORTS.items()}


def test_a_term_of_inherited_constructors_builds_to_its_normal_form(
    program: Program,
) -> None:
    """``Flip(Flip(Plain))`` is ``Plain``, so ``Under`` and ``Combine`` contract.

    The tree is ``Combine(Plain, Empty, Combine(Marked, Empty, Empty))``,
    which the left identity takes to its right part; that part has no redex.
    """
    twice = node("Flip", node("Flip", PLAIN))
    kept = node("Combine", MARKED, EMPTY, EMPTY)
    term = node("Under", twice, node("Wrap", node("Combine", twice, EMPTY, kept)))
    expected = node("Wrap", kept)
    assert built(term, program) == named(expected, program)
    normal = program.run("Notes.Note.normalize", named(term, program)).value
    assert normal == named(expected, program)


def test_the_builders_agree_with_the_rules_on_every_sample(program: Program) -> None:
    """Building node by node, normalizing, and the hand-written reducer agree."""
    changed = 0
    for term in samples():
        expected = named(reduced(term), program)
        assert built(term, program) == expected
        assert program.run("Notes.Note.normalize", named(term, program)).value == (
            expected
        )
        changed += expected != named(term, program)
    assert changed > len(samples()) // 2


def test_source_names_a_builder_through_the_extension_and_the_base() -> None:
    """A program calls the builders by the names the reference gives them."""
    program = loads(
        """\
import modes as M
import trees as T

define extended() : T.Trees.Tree !{} =
    let mode <- T.Trees.Mode.build.Flip(M.Flip(M.Plain))
    let tree <- T.Trees.Tree.build.Combine(mode, T.Empty, T.Empty)
    return tree

define own() : M.Modes.Mode !{} =
    let mode <- M.Modes.Mode.build.Flip(M.Flip(M.Marked))
    return mode
""",
        modules={
            "modes": MODES,
            "trees": "import modes as M\n\n"
            + TREES.replace("extends Modes", "extends M.Modes"),
        },
    )
    assert (
        program.run("extended").value
        == program.run("trees:Trees.Tree.build.Empty").value
    )
    assert (
        program.run("own").value == program.run("modes:Modes.Mode.build.Marked").value
    )


FORMULAS = """\
export syntax Formulas
    sorts
        F : object
    constructors
        Top : F
        Other : F
        Both : F, F -> F
    equations [strategy=nodewise]
        left : Both(Top, M) ~> M
"""

BOXED = """\
import formulas as A

syntax Boxed extends A.Formulas
    sorts
        G : object extends F
    constructors
        Box : G -> G
    equations [strategy=nodewise]
        box : Box(G.Top) ~> G.Top
"""


def test_a_copied_constructor_builds_under_the_name_it_shares() -> None:
    """``Both(Box(Top), Box(Both(Top, Other)))`` over ``G`` is ``Box(Other)``.

    ``Box(Top)`` is ``Top`` by the added rule and ``Both(Top, Other)`` is
    ``Other`` by the inherited one, no rule contracts ``Box(Other)``, and
    the root is ``Both(Top, Box(Other))``. The inherited sort keeps builders
    of its own.
    """
    program = loads(BOXED, modules={"formulas": FORMULAS})
    assert program.qiec is not None
    assert {
        item.name
        for item in program.qiec.computations
        if item.name.startswith("Boxed.") and ".build." in item.name
    } == {
        "Boxed.F.build.Top",
        "Boxed.F.build.Other",
        "Boxed.F.build.Both",
        "Boxed.G.build.Top",
        "Boxed.G.build.Other",
        "Boxed.G.build.Both",
        "Boxed.G.build.Box",
    }

    def build(name: str, *args: Term) -> Term:
        value = program.run(f"Boxed.G.build.{name}", *args).value
        assert isinstance(value, Term)
        return value

    top, other = build("Top"), build("Other")
    kept = Term(op="Box", args=(Term(op="G.Other", args=()),))
    assert build(
        "Both", build("Box", top), build("Box", build("Both", top, other))
    ) == (kept)
    assert build("Both", other, top) == Term(op="G.Both", args=(other, top))


@pytest.mark.parametrize("strategy", ["innermost", "nodewise"])
def test_two_modules_with_one_constructor_name_are_refused(strategy: str) -> None:
    """A builder's name has one constructor, whatever modules the bases are of."""
    other = """\
export syntax Marks
    sorts
        Mark : object
    constructors
        Plain : Mark
"""
    root = f"""\
import modes as M
import marks as K

syntax Joined extends M.Modes, K.Marks
    sorts
        Pair : object
    constructors
        Both : Mode, Mark -> Pair
        Swap : Pair -> Pair
    equations [strategy={strategy}]
        twice : Swap(Swap(P)) ~> P
"""
    with pytest.raises(ModuleError) as caught:
        loads(root, modules={"modes": MODES, "marks": other})
    diagnostic = caught.value.diagnostic
    assert diagnostic.code == "syntax-extension"
    assert (
        "syntax 'Joined' has two constructors 'Plain', one from syntax 'Modes' and "
        "one from syntax 'Marks'"
    ) in diagnostic.message
    assert [item.line for item in diagnostic.related] == [5, 5]
