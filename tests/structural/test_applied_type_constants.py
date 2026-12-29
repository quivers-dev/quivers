"""A data sort whose type is applied to arguments, and how sorts are read.

``Tag : data [type=std.data.Option[Int]]`` states an applied type where
``[type=Mark]`` states a name. The first tests check its parse, its printed
form and what a syntax does with its values. The others check which names of
a ``sorts`` block and of the module a constructor argument reads.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.ast_nodes import OptionType, SyntaxDecl
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.emit import module_to_source
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.parser import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import run_named
from quivers.testing.runner import check_module, run_test


def _outcomes(source: str, modules: dict[str, str] | None = None) -> dict[str, str]:
    """Run every test of a root module, with its imports held in memory.

    Parameters
    ----------
    source : str
        The root module.
    modules : dict of str to str, or None
        The modules the root imports, by dotted path.

    Returns
    -------
    dict of str to str
        Each test's status, with its message when it has one.
    """
    flat = interpret_source(source, loader=MappingLoader(modules or {}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    outcomes = {}
    for test in expansion.module.tests:
        result = run_test(checked, test)
        outcomes[test.name] = " ".join(filter(None, (result.status, result.message)))
    return outcomes


def _refusal(source: str) -> str:
    """The diagnostic a module that does not load gives.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    str
        The diagnostic, with its location.
    """
    with pytest.raises((CompileError, QiecDiagnosticError)) as raised:
        loads(source)
    return str(raised.value)


def _syntax(sorts: str, constructors: str) -> str:
    """A syntax ``S`` with an object sort ``Term`` beside the given entries.

    Parameters
    ----------
    sorts : str
        More lines of its ``sorts`` block.
    constructors : str
        The lines of its ``constructors`` block.

    Returns
    -------
    str
        The declaration.
    """
    return (
        "syntax S\n    sorts\n        Term : object\n"
        f"{sorts}    constructors\n{constructors}"
    )


@pytest.mark.parametrize(
    ("written", "printed"),
    [
        ("Option[Int]", "Option[Int]"),
        ("D.Either[Int, Option[String]]", "D.Either[Int, Option[String]]"),
        ("D.Either[Int, String,]", "D.Either[Int, String]"),
        ("D.Vector[Int](3)", "D.Vector[Int](3)"),
    ],
)
def test_an_applied_type_option_prints_as_it_is_written(written: str, printed: str):
    """Mutations caught: a dropped argument, or a dropped index."""
    source = _syntax(
        f"        Tag : data [type={written}]\n", "        W : Tag -> Term\n"
    )
    module = parse(source)
    (syntax,) = [item for item in module.statements if isinstance(item, SyntaxDecl)]
    (option,) = syntax.sorts[1].options
    assert isinstance(option.value, OptionType)
    assert (option.value.type.line, option.value.type.col) == (4, 25)
    emitted = module_to_source(module)
    assert f"Tag : data [type={printed}]" in emitted
    assert module_to_source(parse(emitted)) == emitted


OPTIONAL = """
family Maybe[A : Type] : Type deriving (Eq)
    constructor Absent : Maybe[A]
    constructor Present : A -> Maybe[A]

""" + _syntax(
    "        Tag : data [type=Maybe[Int]]\n",
    "        Leaf : Tag -> Term\n        Node : Term, Term -> Term\n",
)

VALUES = (
    OPTIONAL
    + """
deriving (Fold) for S.Term

define total(t : S.Term) : Int !{} =
    S.Term.fold[Int](leaf, p -> p[0] + p[1], t)
where
    define leaf(tag : Maybe[Int]) : Int !{} =
        case tag
            Present(n) =>
                return n
            Absent =>
                return 0

test "a fold reads the applied type's value" =
    expect total(Node(Leaf(Present(3)), Node(Leaf(Absent), Leaf(Present(4))))) == 7

test "equality compares the applied type's values" =
    expect S.Term.eq(Leaf(Present(3)), Leaf(Present(3)))
    expect not S.Term.eq(Leaf(Present(3)), Leaf(Present(4)))
    expect not S.Term.eq(Leaf(Present(3)), Leaf(Absent))
"""
)


def test_a_data_sort_holds_an_applied_type():
    """Mutation caught: a sort read as holding the head's name alone."""
    assert _outcomes(VALUES) == {
        "a fold reads the applied type's value": "passed",
        "equality compares the applied type's values": "passed",
    }


SLOT = (
    "import std.semiring\n\nobject Domain : FinSet 1\n"
    + OPTIONAL
    + """
deduction G[W = std.semiring.Boolean] : Domain -> Domain
    constructor tree : S.Term -> Item
    constructor part : S.Term -> Item
    rule left : tree(Node(A, B)) |- part(A)

define verdict(goal : G.Item) : Bool !{} =
    let tree = Node(Leaf(Present(3)), Leaf(Absent))
    let r <- G.Certificate.search(G.weighted_cons(G.tree(tree), true, G.weighted_nil), goal, 20, 2000, G.SearchOrder.Earliest)
    case r
        G.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "a slot holds a term with an applied constant" =
    expect verdict(G.part(Leaf(Present(3))))
    expect not verdict(G.part(Leaf(Present(4))))
"""
)


def test_a_deduction_slot_holds_a_term_with_an_applied_constant():
    """Mutation caught: a slot's field typed by the printed application read
    as one name."""
    assert _outcomes(SLOT) == {"a slot holds a term with an applied constant": "passed"}


RULES = (
    "    equations [strategy=outermost]\n"
    "        double : Node(Leaf(n), Leaf(n)) ~> Leaf(n)\n"
    "        open : Wrap(M) ~> M\n"
    "        assume terminating\n"
)

COMPARED = """
test "equality" =
    expect S.Term.eq(Leaf(Box(3)), Leaf(Box(3)))
    expect not S.Term.eq(Leaf(Box(3)), Leaf(Box(4)))
    expect Leaf(Box(3)) == Leaf(Box(3))
    expect Leaf(Box(3)) != Leaf(Box(4))

test "normalize" =
    expect S.Term.normalize(Node(Wrap(Leaf(Box(3))), Leaf(Box(3)))) == Leaf(Box(3))
    expect S.Term.normalize(Node(Leaf(Box(3)), Leaf(Box(4)))) == Node(Leaf(Box(3)), Leaf(Box(4)))

test "equality of normal forms" =
    expect S.Term.equal_modulo(Node(Leaf(Box(3)), Leaf(Box(3))), Wrap(Leaf(Box(3))))
    expect not S.Term.equal_modulo(Node(Leaf(Box(3)), Leaf(Box(4))), Leaf(Box(3)))
"""

ORDERED = """
test "order and hash" =
    expect S.Term.ord(Leaf(Box(3)), Leaf(Box(3))) == 0
    expect S.Term.ord(Leaf(Box(3)), Leaf(Box(4))) == -1
    expect S.Term.ord(Leaf(Box(4)), Leaf(Box(3))) == 1
    expect S.Term.hash(Leaf(Box(3))) == S.Term.hash(Leaf(Box(3)))
    expect S.Term.hash(Leaf(Box(3))) != S.Term.hash(Leaf(Box(4)))
"""

FIRES = """
export define fires(a : Int, b : Int) : Bool !{} =
    let same <- S.Term.equal_modulo(Node(Leaf(Box(a)), Leaf(Box(b))), Leaf(Box(a)))
    return same
"""


def _boxes(family: str, type_: str) -> str:
    """A syntax over a family of boxes, whose rule compares two boxes.

    Parameters
    ----------
    family : str
        The family's declaration.
    type_ : str
        The type of the ``Tag`` sort's values.

    Returns
    -------
    str
        The two declarations.
    """
    return (
        family
        + _syntax(
            f"        Tag : data [type={type_}]\n",
            "        Leaf : Tag -> Term\n"
            "        Node : Term, Term -> Term\n"
            "        Wrap : Term -> Term\n",
        )
        + RULES
    )


@pytest.mark.parametrize("derived", ["", " deriving (Eq)", " deriving (Eq, Ord, Hash)"])
@pytest.mark.parametrize(
    ("head", "field", "type_"),
    [("Box[A : Type]", "A -> Box[A]", "Box[Int]"), ("Box", "Int -> Box", "Box")],
    ids=["applied", "plain"],
)
def test_a_syntax_compares_and_rewrites_by_a_constant(
    head: str, field: str, type_: str, derived: str
) -> None:
    """Mutation caught: the equality of a constant's type decided before the
    family's constructors are declared, which leaves a syntax over a family
    without an instance with no ``eq``, ``normalize`` or ``equal_modulo``."""
    family = f"family {head} : Type{derived}\n    constructor Box : {field}\n\n"
    source = _boxes(family, type_)
    ordered = "Ord" in derived
    names = ["equality", "normalize", "equality of normal forms"]
    if ordered:
        names.append("order and hash")
    tests = COMPARED + (ORDERED if ordered else "")
    assert _outcomes(source + tests) == dict.fromkeys(names, "passed")
    module = loads(source + FIRES).qiec
    assert module is not None
    assert bool(run_named(module, "fires", (3, 3)).value)
    assert not bool(run_named(module, "fires", (3, 4)).value)


BOX = "family Box[A : Type] : Type\n    constructor Box : A -> Box[A]\n\n"

NEST = (
    "family Nest[A : Type] : Type\n"
    "    constructor End : Nest[A]\n"
    "    constructor Deep : A, Nest[Box[A]] -> Nest[A]\n\n"
)


@pytest.mark.parametrize(
    ("families", "type_", "line"),
    [
        (BOX, "Box[Real]", 7),
        (BOX, "Box[Int -> Int]", 7),
        (BOX + NEST, "Nest[Int]", 11),
    ],
    ids=["real", "function", "never repeating"],
)
def test_an_applied_type_without_decidable_equality_is_refused(
    families: str, type_: str, line: int
) -> None:
    """Mutation caught: a sort check that admits every applied family."""
    message = _refusal(
        families
        + _syntax(f"        Tag : data [type={type_}]\n", "        W : Tag -> Term\n")
    )
    assert message == (
        f"<source>:{line}:25: [qiec-type] syntax 'S': sort 'Tag' holds values of "
        f"{type_}, whose equality is not decidable: it is not a closed family of "
        f"exact values, and no instance {type_}.eq is declared or derived; derive "
        f"Eq for {type_}"
    )


def test_an_applied_type_must_exist():
    unknown = _refusal(
        _syntax("        Tag : data [type=Gone[Int]]\n", "        W : Tag -> Term\n")
    )
    assert "<source>:4:25:" in unknown
    assert "and Gone[Int] is none" in unknown


def test_only_a_data_sort_states_an_applied_type():
    message = _refusal(
        "syntax S\n    sorts\n        Term : object [type=Maybe[Int]]\n"
        "    constructors\n        Nil : Term\n"
    )
    assert "the type option states the values of a `data` sort" in message


def test_a_mistyped_sort_is_named_where_it_is_written():
    """A constructor argument that is neither a sort nor a type, one letter
    from a sort, is refused at its constructor."""
    message = _refusal(_syntax("", "        Wrap : Trem -> Term\n"))
    assert "<source>:5:8:" in message
    assert (
        "a constructor takes 'Trem', which is neither a sort of the signature's "
        "`sorts` block nor a type in scope"
    ) in message


@pytest.mark.parametrize(
    ("sort", "kind"), [("Term", "object"), ("Ix", "data [type=Int]")]
)
def test_a_qualified_sort_of_the_syntax_itself_is_refused(sort: str, kind: str):
    """An own sort is written bare whatever its kind."""
    extra = "" if sort == "Term" else f"        {sort} : {kind}\n"
    message = _refusal(
        _syntax(extra, f"        Nil : Term\n        Wrap : S.{sort} -> Term\n")
    )
    assert (
        f"S.{sort} is a sort of this syntax; write its name as the `sorts` block "
        "declares it"
    ) in message


HIDING = (
    """
family Tag : Type deriving (Eq)
    constructor Mark : Tag

"""
    + _syntax(
        "        Tag : data [type=Int]\n",
        "        Leaf : Tag -> Term\n",
    )
    + """
deriving (Fold) for S.Term

define raised(t : S.Term) : Int !{} =
    S.Term.fold[Int](leaf, t)
where
    define leaf(n : Int) : Int !{} =
        return n + 1

test "the argument is the sort" =
    expect raised(Leaf(4)) == 5
"""
)


def test_a_sort_hides_a_type_of_the_module_with_its_name():
    """Mutation caught: a sort's name resolved as the module's type, whose
    value ``Leaf(4)`` would not hold."""
    assert _outcomes(HIDING) == {"the argument is the sort": "passed"}


LIBRARY = (
    """
export family Mark : Type deriving (Eq)
    constructor Plain : Mark
    constructor Starred : Mark

export """
    + _syntax("", "        Leaf : Mark -> Term\n")
    + """
deriving (Fold) for S.Term
"""
)

IMPORTER = """import lib as L

family Mark : Type deriving (Eq)
    constructor Only : Mark

family Term : Type deriving (Eq)
    constructor Other : Term

test "the library's argument is the library's type" =
    expect L.S.Term.eq(L.Leaf(L.Starred), L.Leaf(L.Starred))
    expect not L.S.Term.eq(L.Leaf(L.Starred), L.Leaf(L.Plain))
"""


def test_an_importer_with_types_of_the_same_names_changes_nothing():
    """Mutation caught: a sort or a constant of an imported syntax read in
    the importing module's scope."""
    assert _outcomes(IMPORTER, {"lib": LIBRARY}) == {
        "the library's argument is the library's type": "passed"
    }
