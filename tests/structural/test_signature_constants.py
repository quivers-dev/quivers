"""A constant of a fibred signature: a closed type a constructor holds as a leaf.

A data sort ``Tag : data [type=Mark]`` holds the values of any closed type
in scope whose equality is decidable, and a constructor argument may name
such a type directly, another syntax's sort ``Types.Type`` among them. The
signature holds the value opaquely: a derived fold and a derived quote read
it as a leaf, equality, order, hash and show defer to the type's instances,
and shifting or instantiating a binder of the signature leaves the value,
and every variable of its own syntax inside it, as written. A deduction's
slot holds the signature's terms with the constant inside, and a binder
binds no constant. A type with no decidable equality is refused at the
attribute naming it, and a neural encoder or decoder over a signature with
a constant is refused at its own declaration, on the Python surface as on
the language's.
"""

from __future__ import annotations

import didactic.api as dx
import pytest

from quivers.dsl import loads
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.structural.decoder import Decoder
from quivers.structural.encoder import Encoder
from quivers.structural.families import SignatureFamilyError, signature_families
from quivers.structural.signature import Constructor, Signature, Sort, make_term
from quivers.testing.runner import check_module, run_test


def _outcomes(source: str, modules: dict[str, str] | None = None) -> dict[str, str]:
    """Run every test of a root module, with its imports held in memory.

    Parameters
    ----------
    source : str
        The root module.
    modules : dict[str, str] or None
        The modules the root imports, by dotted path.

    Returns
    -------
    dict[str, str]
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


MARK = """
export family Mark : Type deriving (Eq)
    constructor Plain : Mark
    constructor Starred : Mark
"""

TAGGED = (
    MARK
    + """
export family Shape : Type deriving (Eq)
    constructor Tip : Mark -> Shape
    constructor Fork : Shape, Shape -> Shape

meta define shaping : Morph !{} =
    let leaf = MorphClause("Leaf", ValueCall("Tip", SeqCons(ValueVar("arg0"), SeqNil)))
    let node = MorphClause("Node", ValueCall("Fork", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    let flagged = MorphClause("Flagged", ValueVar("arg1"))
    return Morph(SeqCons(leaf, SeqCons(flagged, SeqCons(node, SeqNil))))

export syntax Tagged
    sorts
        Tree : object
        Tag : data [type=Mark]
        Flag : data [type=Bool]
    constructors
        Leaf : Tag -> Tree
        Flagged : Flag, Tree -> Tree
        Node : Tree, Tree -> Tree

deriving (Fold) for Tagged.Tree

deriving (Quote[Shape via shaping]) for Tagged.Tree

define starred(t : Tagged.Tree) : Int !{} =
    Tagged.Tree.fold[Int](leaf, flagged, node, t)
where
    define leaf(tag : Mark) : Int !{} =
        case tag
            Starred =>
                return 1
            Plain =>
                return 0
    define flagged(pair : Bool * Int) : Int !{} =
        let (flag, count) = pair
        if flag then
            return count
        else
            return 0
    define node(pair : Int * Int) : Int !{} =
        let (a, b) = pair
        return a + b

test "a fold reads a tag as a leaf" =
    expect starred(Node(Leaf(Starred), Node(Leaf(Plain), Leaf(Starred)))) == 2
    expect starred(Flagged(false, Leaf(Starred))) == 0

test "a quote keeps each tag" =
    expect Shape.eq(Tagged.Tree.quote(Node(Leaf(Plain), Leaf(Starred))), Fork(Tip(Plain), Tip(Starred)))
    expect not Shape.eq(Tagged.Tree.quote(Leaf(Plain)), Tip(Starred))

test "equality reads a tag by its type's equality" =
    expect Node(Leaf(Plain), Leaf(Starred)) == Node(Leaf(Plain), Leaf(Starred))
    expect not (Node(Leaf(Plain), Leaf(Starred)) == Node(Leaf(Plain), Leaf(Plain)))
    expect not (Flagged(true, Leaf(Plain)) == Flagged(false, Leaf(Plain)))
    expect Tagged.Tree.eq(Leaf(Starred), Leaf(Starred))
    expect not Tagged.Tree.eq(Leaf(Plain), Leaf(Starred))
    expect not Tagged.Tree.eq(Flagged(true, Leaf(Plain)), Flagged(false, Leaf(Plain)))
"""
)


def test_a_data_sort_holds_a_declared_type():
    """Mutations caught: a constant compared by a primitive equality, which
    cannot compare two ``Mark`` values; a fold or a quote that recurs into
    the tag instead of passing it to the clause."""
    assert _outcomes(TAGGED) == {
        "a fold reads a tag as a leaf": "passed",
        "a quote keeps each tag": "passed",
        "equality reads a tag by its type's equality": "passed",
    }


TYPES = """
syntax Types
    sorts
        Type : object
        Name : data
    constructors
        Base : Name -> Type
        Arrow : Type, Type -> Type
        Every : (a : Type).Type -> Type
"""

LAMBDA = (
    TYPES
    + """
syntax Lambda
    sorts
        Term : object
        Annotation : object
        Name : data
    constructors
        Given : Types.Type -> Annotation
        Omitted : Annotation
        Const : Name -> Term
        Ann : Types.Type, Term -> Term
        Lam : Annotation, (x : Term).Term -> Term
        App : Term, Term -> Term
"""
)

EQUATIONS = """    equations [strategy=outermost]
        beta : App(Lam(A, x. M[x]), N) ~> M[N]
        assume terminating
"""

_HOLDS = """
define holds(rows : D.WeightedItems, wanted : D.Item) : Bool !{} =
    case rows
        D.weighted_nil =>
            return false
        D.weighted_cons(item, weight, tail) =>
            let same = item == wanted
            if same then
                return weight
            else
                holds(tail, wanted)

define derives(start : D.Item, wanted : D.Item) : Bool !{} =
    let facts = D.weighted_cons(start, true, D.weighted_nil)
    let rows <- D.closure(facts)
    holds(rows, wanted)
"""

OPENED = (
    "import std.semiring\n\nobject Domain : FinSet 1\n"
    + LAMBDA
    + """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms done
    constructor given : Lambda.Term -> Item
    constructor opened : Lambda.Term -> Item
    constructor sorted : Types.Type -> Item
    constructor noted : Lambda.Annotation -> Item
    rule open : given(Lam(A, x. M[x])) |- opened(M[Const("c")])
    rule result : sorted(Arrow(A, B)) |- sorted(B)
    rule annotation : noted(Given(T)) |- sorted(T)
"""
    + _HOLDS
    + """
test "a term holds a type of another syntax" =
    expect Given(Arrow(Base("e"), Base("t"))) == Given(Arrow(Base("e"), Base("t")))
    expect not (Given(Base("e")) == Given(Base("t")))
    expect not (Ann(Base("e"), Const("c")) == Ann(Base("t"), Const("c")))

test "opening a term binder leaves a type and its own variables as written" =
    expect derives(D.given(Lam(Omitted, Ann(Types.Type.var(0), Lambda.Term.var(0)))), D.opened(Ann(Types.Type.var(0), Const("c"))))
    expect derives(D.given(Lam(Omitted, Ann(Every(Types.Type.var(1)), Lambda.Term.var(0)))), D.opened(Ann(Every(Types.Type.var(1)), Const("c"))))
    expect not derives(D.given(Lam(Omitted, Ann(Every(Types.Type.var(1)), Lambda.Term.var(0)))), D.opened(Ann(Every(Types.Type.var(0)), Const("c"))))
    expect derives(D.given(Lam(Given(Base("e")), Ann(Base("t"), Lambda.Term.var(0)))), D.opened(Ann(Base("t"), Const("c"))))

test "a slot holds a type of another syntax" =
    expect derives(D.noted(Given(Arrow(Base("e"), Base("t")))), D.sorted(Base("t")))
    expect not derives(D.noted(Given(Arrow(Base("e"), Base("t")))), D.sorted(Base("e")))
"""
)


def test_a_constructor_holds_another_syntaxs_sort():
    """Mutations caught: a binder of ``Lambda`` that shifts or instantiates
    the variables of ``Types`` inside a constant, which turns
    ``Every(var(1))`` into ``Every(var(0))``; a constant compared by
    reference rather than by its syntax's equality."""
    assert _outcomes(OPENED) == {
        "a term holds a type of another syntax": "passed",
        "opening a term binder leaves a type and its own variables as written": "passed",
        "a slot holds a type of another syntax": "passed",
    }


def test_an_equated_sort_keeps_its_slot_refusal_beside_a_constant():
    """A slot of ``Types.Type`` and of ``Lambda.Annotation`` is admitted, a
    slot of ``Lambda.Term``, on which an equation acts, keeps its refusal."""
    source = (
        "import std.semiring\n\nobject Domain : FinSet 1\n"
        + LAMBDA
        + EQUATIONS
        + """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms done
    constructor sorted : Types.Type -> Item
    constructor noted : Lambda.Annotation -> Item
    rule annotation : noted(Given(T)) |- sorted(T)
"""
    )
    loads(source)
    refused = source.replace(
        "    constructor noted : Lambda.Annotation -> Item\n",
        "    constructor noted : Lambda.Annotation -> Item\n"
        "    constructor checked : Lambda.Term -> Item\n",
    )
    message = _refusal(refused)
    assert "on which an equation of syntax 'Lambda' acts" in message


FEATURES = """
export syntax Features
    sorts
        Bundle : object
        Label : data
    constructors
        Empty : Bundle
        Feature : Label, Label, Bundle -> Bundle

deriving (Fold) for Features.Bundle

export family Bundle : Type = Features.Bundle
"""

CATEGORIES = """
import features as F

export syntax Categories
    sorts
        Category : object
        Name : data
    constructors
        Atom : Name -> Category
        Featured : Name, F.Features.Bundle -> Category
        Forward : Category, Category -> Category

deriving (Fold) for Categories.Category

define size(c : Categories.Category) : Int !{} =
    Categories.Category.fold[Int](atom, featured, forward, c)
where
    define atom(name : String) : Int !{} =
        return 1
    define featured(fields : String * F.Bundle) : Int !{} =
        let (name, bundle) = fields
        let count <- F.Features.Bundle.fold[Int](empty, feature, bundle)
        return 1 + count
    define forward(pair : Int * Int) : Int !{} =
        let (a, b) = pair
        return a + b
    define empty(nothing : Unit) : Int !{} =
        return 0
    define feature(fields : String * String * Int) : Int !{} =
        let (key, value, rest) = fields
        return rest + 1

test "a featured atom holds a bundle of an imported syntax" =
    expect size(Forward(Atom("s"), Featured("np", F.Feature("n", "sg", F.Feature("p", "3", F.Empty))))) == 4
    expect not (Featured("np", F.Feature("n", "sg", F.Empty)) == Featured("np", F.Feature("n", "pl", F.Empty)))
"""


def test_a_constructor_holds_an_imported_syntaxs_sort():
    """A category atom holds a feature bundle of another module's syntax,
    which the fold passes to its clause whole."""
    assert _outcomes(CATEGORIES, {"features": FEATURES}) == {
        "a featured atom holds a bundle of an imported syntax": "passed"
    }


CHAINS = """
export family Pronunciation : Type deriving (Eq)
    constructor Pending : Pronunciation
    constructor Fixed : Pronunciation
"""

DERIVATIONS = """
import chains as M
open M

export syntax Derivation
    sorts
        Tree : object
        Index : data [type=Int]
        Spell : data [type=Pronunciation]
    constructors
        Leaf : Index -> Tree
        Join : Spell, Tree, Tree -> Tree
        Attract : Index, Spell, Tree -> Tree

deriving (Fold) for Derivation.Tree

export family Tree : Type = Derivation.Tree

define fixed(t : Tree) : Int !{} =
    Derivation.Tree.fold[Int](leaf, join, attract, t)
where
    define leaf(i : Int) : Int !{} =
        return 0
    define join(step : Pronunciation * Int * Int) : Int !{} =
        let (spell, a, b) = step
        let here = spell == Fixed
        if here then
            return 1 + a + b
        else
            return a + b
    define attract(step : Int * Pronunciation * Int) : Int !{} =
        let (_, spell, a) = step
        let here = spell == Fixed
        if here then
            return 1 + a
        else
            return a

test "a derivation holds an index and a pronunciation" =
    expect fixed(Join(Pending, Leaf(0), Attract(0, Fixed, Leaf(1)))) == 1
    expect not (Attract(0, Fixed, Leaf(1)) == Attract(0, Pending, Leaf(1)))
"""


def test_a_derivation_holds_a_pronunciation_of_another_module():
    """A proof term of a grammar holds an integer index and a value of a
    family another module declares, under an alias of its sort."""
    assert _outcomes(DERIVATIONS, {"chains": CHAINS}) == {
        "a derivation holds an index and a pronunciation": "passed"
    }


def _syntax(sorts: str, constructors: str, prefix: str = "") -> str:
    return (
        f"{prefix}\nsyntax S\n    sorts\n        Term : object\n{sorts}"
        f"    constructors\n{constructors}"
    )


GENERATED = """
meta define marks() : Seq[SynDecl] !{} =
    let plain = ConstructorSig("Plain", SeqNil, SeqNil, TypeName("Mark"))
    let starred = ConstructorSig("Starred", SeqNil, SeqNil, TypeName("Mark"))
    return SeqCons(DeclFamily("Mark", SeqNil, SeqNil, SeqCons(plain, SeqCons(starred, SeqNil))), SeqNil)

$marks()

syntax Tagged
    sorts
        Tree : object
        Tag : data [type=Mark]
    constructors
        Leaf : Tag -> Tree
        Node : Tree, Tree -> Tree

deriving (Fold) for Tagged.Tree

define leaves(t : Tagged.Tree) : Int !{} =
    Tagged.Tree.fold[Int](m -> 1, p -> p[0] + p[1], t)

test "a fold reads a generated tag" =
    expect leaves(Node(Leaf(Plain), Leaf(Starred))) == 2
"""


def test_a_data_sort_holds_a_type_a_splice_declares():
    """Mutation caught: a syntax admitted to the meta phase although the type
    of its constant exists only once the meta phase has run."""
    assert _outcomes(GENERATED) == {"a fold reads a generated tag": "passed"}


def test_a_type_without_decidable_equality_is_refused_at_the_attribute():
    """Mutation caught: a constant admitted without an equality, which
    leaves the signature's ``eq`` without a case for it."""
    message = _refusal(
        _syntax(
            "        Mass : data [type=Weight]\n",
            "        Leaf : Mass -> Term\n",
            "family Weight : Type\n    constructor Weight : Real -> Weight\n",
        )
    )
    assert "<source>:7:21:" in message
    assert (
        "sort 'Mass' holds values of Weight, whose equality is not decidable: "
        "it is not a closed family of exact values, and no instance Weight.eq "
        "is declared or derived; derive Eq for Weight"
    ) in message


def test_a_type_with_a_derived_equality_is_admitted():
    loads(
        _syntax(
            "        Mass : data [type=Weight]\n",
            "        Leaf : Mass -> Term\n",
            "family Weight : Type deriving (Eq)\n"
            "    constructor Weight : Real -> Weight\n",
        )
    )


@pytest.mark.parametrize(
    ("sorts", "constructors", "message"),
    [
        (
            "",
            "        Poly : (a : Types.Type).Term -> Term\n",
            "constructor 'Poly' binds 'a' of 'Types.Type', which is no sort of "
            "its `sorts` block; a binder binds a variable of an object or index "
            "sort of its own syntax, and the variables of another syntax's sort "
            "are that syntax's to bind",
        ),
        (
            "",
            "        Wrap : Types.Type, (a : Types.Type).Term -> Term\n",
            "constructor 'Wrap' binds 'a' of 'Types.Type', which is no sort of "
            "its `sorts` block",
        ),
        (
            "",
            "        Wrap : S.Term -> Term\n",
            "S.Term is a sort of this syntax; write its name as the `sorts` "
            "block declares it",
        ),
        (
            "",
            "        Wrap : Nowhere -> Term\n",
            "a constructor takes 'Nowhere', which is neither a sort of the "
            "signature's `sorts` block nor a type in scope",
        ),
        (
            "        Tag : data [type=Nowhere]\n",
            "        Wrap : Tag -> Term\n",
            "sort 'Tag': a data sort holds Int, String, Real values or the values "
            "of a type in scope, and Nowhere is none",
        ),
        (
            "        Tag : data [type=Types.Type, vocab=[0]]\n",
            "        Wrap : Tag -> Term\n",
            "sort 'Tag' holds values of Types.Type; a vocabulary lists literal "
            "values of Int, String, Real, and Types.Type has none",
        ),
    ],
    ids=[
        "foreign binder",
        "bound constant",
        "own sort",
        "unknown",
        "unknown type",
        "vocab",
    ],
)
def test_an_ill_formed_constant_is_refused(sorts: str, constructors: str, message: str):
    assert message in _refusal(_syntax(sorts, constructors, TYPES))


@pytest.mark.parametrize(
    ("component", "role", "article"),
    [
        ("encoder E : S\n    dim Term = 4\n", "encoder", "an"),
        ("decoder P : S [depth=1]\n    body |-> recursive\n", "decoder", "a"),
    ],
    ids=["encoder", "decoder"],
)
def test_a_neural_component_over_a_constant_is_refused_at_its_declaration(
    component: str, role: str, article: str
):
    source = _syntax(
        "", "        Wrap : Types.Type -> Term\n        Nil : Term\n", TYPES
    )
    message = _refusal(source + "\n" + component)
    line = source.count("\n") + 2
    assert f"<source>:{line}:0:" in message
    assert (
        f"{role} {component.split()[1]!r}: syntax 'S' has constructor 'Wrap' "
        f"holding values of Types.Type; {article} {role} embeds a data leaf by "
        "its Int, String or Real value, and a value of Types.Type has none"
    ) in message


def _constant_signature() -> Signature:
    """A signature whose constructor ``Wrap`` holds a constant of type ``Mark``.

    Returns
    -------
    Signature
        The signature.
    """
    return Signature(
        name="S",
        sorts_t=(
            Sort(name="Term", kind="object"),
            Sort(name="Tag", kind="data", constant="Mark"),
        ),
        constructors_t=(
            Constructor(name="Wrap", domain=("Tag",), codomain="Term"),
            Constructor(name="Nil", domain=(), codomain="Term"),
        ),
    )


def test_the_python_surface_refuses_a_constant_where_it_has_no_form():
    """A structural term holds Int, String or Real values at a data
    position, so a constant has no term form, and a Python encoder or
    decoder over the signature is refused at its construction."""
    signature = _constant_signature()
    families = signature_families(signature, "main")
    with pytest.raises(
        SignatureFamilyError,
        match="sort 'Tag' of signature 'S' holds values of Mark; .* no term form",
    ):
        families.value(make_term("Wrap", 1), "Term")
    with pytest.raises(ValueError, match="encoder 'E': syntax 'S' has constructor"):
        Encoder("E", signature, {"Term": 4}, {}, {}, {})
    with pytest.raises(ValueError, match="decoder 'P': syntax 'S' has constructor"):
        Decoder("P", signature, {"Term": 4}, 2, {}, {}, {}, lambda e, c: e, {})


def test_a_constant_admits_no_stated_type_or_vocabulary():
    with pytest.raises(dx.ValidationError, match="sort 'Tag' holds values of Mark"):
        Sort(name="Tag", kind="data", constant="Mark", stated_type="Int")
    with pytest.raises(dx.ValidationError, match="of kind 'object' has no value type"):
        Sort(name="Tag", kind="object", constant="Mark")
