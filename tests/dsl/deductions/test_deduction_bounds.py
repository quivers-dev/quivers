"""Generic code over what every deduction provides: ``Deduction[W = I] extends S``.

A deduction bound states, besides the core's items, the members every
deduction provides (`quivers.dsl.deduction_interface`): the weight sort
``W`` with the operations of ``std.semiring.Semiring``, the weighted fact
list with the queries over it, and, when the bound fixes a semiring whose
algebra is Boolean, the finite witnesses. These tests state one proof
search over the bound and apply it to three calculi extending one core
(the non-associative, the associative and a multimodal Lambek calculus),
from the root module and from a second and a third importing module; run
generic code over abstract weights at a Boolean, a counting and a log
deduction; check the generated members against the interface's
statement of them; and pin every refusal.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads, parse
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.deduction_interface import (
    DEDUCTION_INTERFACE,
    WEIGHT_SORT,
    MemberFunctionType,
    MemberProductType,
    MemberType,
    MemberTypeVariable,
    NamedMemberType,
)
from quivers.dsl.emit import module_to_source
from quivers.dsl.loading import check_module_language
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.module import QiecModule
from quivers.qiec.types import render_static
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

#: Three Lambek calculi over one core: modes are data in the items, and the
#: associative and the multimodal calculi add structure by views.
CALCULI = """import std.semiring

object Domain : FinSet 1

export family Mode : Type deriving (Eq, Show)
    constructor Plain : Mode
    constructor Named : String -> Mode

export family Direction : Type deriving (Eq, Show)
    constructor Leftward : Direction
    constructor Rightward : Direction

export family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Slash : Direction, Mode, Formula, Formula -> Formula
    constructor Times : Mode, Formula, Formula -> Formula

theory NL
    sorts Structure
    operations
        fork : Structure, Structure -> Structure

theory L
    include NL
    equations
        associate : fork(fork(x, y), z) = fork(x, fork(y, z))

theory NLP
    include NL
    equations
        exchange : fork(x, y) = fork(y, x)

export deduction signature Core
    atoms need, sub, done
    constructor hyp : Formula -> Item
    constructor node : Mode, Item, Item -> Item
    constructor binary : Mode -> Item
    constructor alt : Item, Item -> Item
    rule plain_mode : |- binary(Plain)
    rule demand : need(G, C) |- sub(G)
    rule left_part : sub(node(M, X, Y)) |- sub(X)
    rule right_part : sub(node(M, X, Y)) |- sub(Y)
    rule axiom : sub(hyp(A)) |- done(hyp(A), A)
    rule over_elim : done(X, Slash(Rightward, M, A, B)), done(Y, B), sub(node(M, X, Y)), binary(M) |- done(node(M, X, Y), A)
    rule under_elim : done(X, B), done(Y, Slash(Leftward, M, A, B)), sub(node(M, X, Y)), binary(M) |- done(node(M, X, Y), A)
    rule over_argument : done(X, Slash(Rightward, M, A, B)), sub(node(M, X, Y)), binary(M) |- need(Y, B)
    rule under_argument : done(Y, Slash(Leftward, M, A, B)), sub(node(M, X, Y)), binary(M) |- need(X, B)
    rule over_open : need(G, Slash(Rightward, M, A, B)), binary(M) |- need(node(M, G, hyp(B)), A)
    rule over_intro : need(G, Slash(Rightward, M, A, B)), done(node(M, G, hyp(B)), A), binary(M) |- done(G, Slash(Rightward, M, A, B))
    rule under_open : need(G, Slash(Leftward, M, A, B)), binary(M) |- need(node(M, hyp(B), G), A)
    rule under_intro : need(G, Slash(Leftward, M, A, B)), done(node(M, hyp(B), G), A), binary(M) |- done(G, Slash(Leftward, M, A, B))
    rule times_open_left : need(node(M, X, Y), Times(M, A, B)), binary(M) |- need(X, A)
    rule times_open_right : need(node(M, X, Y), Times(M, A, B)), binary(M) |- need(Y, B)
    rule times_intro : need(node(M, X, Y), Times(M, A, B)), done(X, A), done(Y, B), binary(M) |- done(node(M, X, Y), Times(M, A, B))
    rule times_left : sub(hyp(Times(M, A, B))), binary(M) |- alt(hyp(Times(M, A, B)), node(M, hyp(A), hyp(B)))
    rule alt_left : alt(X, Z), sub(node(M, X, Y)) |- alt(node(M, X, Y), node(M, Z, Y))
    rule alt_right : alt(Y, Z), sub(node(M, X, Y)) |- alt(node(M, X, Y), node(M, X, Z))
    rule alt_demand : alt(X, Z) |- sub(Z)
    rule alt_goal : need(G, C), alt(G, Z) |- need(Z, C)
    rule alt_done : alt(X, Z), done(Z, C) |- done(X, C)

view l_plain : L -> Core
    Structure => Item
    fork(x, y) => node(Plain, x, y)

view nlp_j : NLP -> Core
    Structure => Item
    fork(x, y) => node(Named("j"), x, y)

deduction signature JMode
    extends Core
    rule j_mode : |- binary(Named("j"))

export deduction NLD[W = std.semiring.Boolean] : Domain -> Domain
    extends Core

export deduction LD[W = std.semiring.Boolean] : Domain -> Domain
    extends Core, l_plain

export deduction JD[W = std.semiring.Boolean] : Domain -> Domain
    extends Core, JMode, nlp_j

"""

#: One proof search, stated once over the bound.
PROVED = """define proved(module K : Deduction[W = std.semiring.Boolean] extends __CORE__, g : K.Item, c : __FORMULA__) : Bool !{} =
    let facts = K.weighted_cons(K.need(g, c), true, K.weighted_nil)
    let r <- K.Certificate.search(facts, K.done(g, c), 5000, 500000, K.SearchOrder.Earliest)
    case r
        K.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false
"""

#: The verdicts of the search at each calculus, as a test body over the
#: calculi's names (``__C__`` qualifies them) and the search's (``__P__``).
VERDICTS = """test "one search over every extension of the core" =
    let a = __C__Atom("a")
    let b = __C__Atom("b")
    let c = __C__Atom("c")
    let plain = __C__Plain
    let j = __C__Named("j")
    let ab = __C__Slash(__C__Rightward, plain, a, b)
    let bc = __C__Slash(__C__Rightward, plain, b, c)
    let ac = __C__Slash(__C__Rightward, plain, a, c)
    let jab = __C__Slash(__C__Rightward, j, a, b)
    expect __P__proved(__C__NLD, __C__NLD.node(plain, __C__NLD.hyp(ab), __C__NLD.hyp(b)), a)
    expect not __P__proved(__C__NLD, __C__NLD.node(plain, __C__NLD.hyp(b), __C__NLD.hyp(ab)), a)
    expect not __P__proved(__C__NLD, __C__NLD.node(plain, __C__NLD.hyp(ab), __C__NLD.hyp(bc)), ac)
    expect __P__proved(__C__LD, __C__LD.node(plain, __C__LD.hyp(ab), __C__LD.hyp(bc)), ac)
    expect __P__proved(__C__JD, __C__JD.node(j, __C__JD.hyp(b), __C__JD.hyp(jab)), a)
    expect not __P__proved(__C__JD, __C__JD.node(plain, __C__JD.hyp(b), __C__JD.hyp(ab)), a)
    expect not __P__proved(__C__NLD, __C__NLD.node(j, __C__NLD.hyp(jab), __C__NLD.hyp(b)), a)
"""

TITLE = "one search over every extension of the core"


def _outcomes(root: str, modules: dict[str, str]) -> dict[str, str]:
    """Each test's outcome in a root module importing others, by title.

    Generic code is checked against its bounds first, as ``qvr check``
    checks it, then each instance runs.

    Parameters
    ----------
    root : str
        The root module.
    modules : dict[str, str]
        The modules it may import, by dotted path.

    Returns
    -------
    dict[str, str]
        Each test's status.
    """
    flat = interpret_source(root, loader=MappingLoader(modules))
    check_module_language(flat, module_name="main", file_path="main.qvr")
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def _proved(core: str, formula: str) -> str:
    """The search over a core and a formula type, as their names are written."""
    return PROVED.replace("__CORE__", core).replace("__FORMULA__", formula)


def _verdicts(calculi: str, search: str) -> str:
    """The verdicts, with the calculi and the search reached by prefixes."""
    return VERDICTS.replace("__C__", calculi).replace("__P__", search)


def test_one_search_over_three_calculi_in_the_root():
    root = CALCULI + "\n" + _proved("Core", "Formula") + "\n" + _verdicts("", "")
    assert _outcomes(root, {}) == {TITLE: "passed"}


def test_the_search_from_a_second_module_at_calculi_from_a_third():
    """The calculi, the search, and the verdicts each in a module of their own."""
    queries = "import std.semiring\nimport pkg.calculi as C\n\nexport " + _proved(
        "C.Core", "C.Formula"
    )
    root = "import pkg.calculi as C\nimport pkg.queries as Q\n\n" + _verdicts(
        "C.", "Q."
    )
    outcomes = _outcomes(root, {"pkg.calculi": CALCULI, "pkg.queries": queries})
    assert outcomes == {TITLE: "passed"}


def test_the_search_relayed_through_a_third_module():
    """The root reaches the search only through a module that calls it."""
    queries = "import std.semiring\nimport pkg.calculi as C\n\nexport " + _proved(
        "C.Core", "C.Formula"
    )
    relay = (
        "import pkg.calculi as C\nimport pkg.queries as Q\n\n"
        "export define associative() : Bool !{} =\n"
        '    let a = C.Atom("a")\n'
        '    let b = C.Atom("b")\n'
        '    let c = C.Atom("c")\n'
        "    let ab = C.Slash(C.Rightward, C.Plain, a, b)\n"
        "    let bc = C.Slash(C.Rightward, C.Plain, b, c)\n"
        "    let ac = C.Slash(C.Rightward, C.Plain, a, c)\n"
        "    let l <- Q.proved(C.LD, C.LD.node(C.Plain, C.LD.hyp(ab), C.LD.hyp(bc)), ac)\n"
        "    let nl <- Q.proved(C.NLD, C.NLD.node(C.Plain, C.NLD.hyp(ab), C.NLD.hyp(bc)), ac)\n"
        "    return l && not nl\n"
    )
    root = 'import pkg.relay as R\n\ntest "relayed" =\n    expect R.associative()\n'
    outcomes = _outcomes(
        root, {"pkg.calculi": CALCULI, "pkg.queries": queries, "pkg.relay": relay}
    )
    assert outcomes == {"relayed": "passed"}


#: One core, a Boolean, a counting and a log deduction extending it.
STEPS = """import std.semiring

object Domain : FinSet 1

deduction signature Steps
    atoms need, done, a
    rule finish : need(a) |- done(a)

deduction B[W = std.semiring.Boolean] : Domain -> Domain
    extends Steps

deduction C[W = std.semiring.Counting] : Domain -> Domain
    extends Steps
    rule twice : need(X) |- done(X)

deduction L : Domain -> Domain
    extends Steps
"""

#: Generic code over abstract weights: the operations, the fact list and a
#: query, with a case over the list.
ABSTRACT = """define two(module K : Deduction extends Steps) : K.W !{} =
    let o <- K.W.one()
    K.W.plus(o, o)

define done_weight(module K : Deduction extends Steps, facts : K.WeightedItems) : K.W !{} =
    case facts
        K.weighted_cons(K.done(_), w, _) =>
            return w
        K.weighted_cons(_, _, rest) =>
            done_weight(K, rest)
        _ =>
            K.W.zero()

define derived(module K : Deduction extends Steps) : K.W !{} =
    let o <- K.W.one()
    let facts <- K.closure(K.weighted_cons(K.need(K.a), o, K.weighted_nil))
    done_weight(K, facts)

define absorbed(module K : Deduction extends Steps) : K.W !{} =
    let z <- K.W.zero()
    let t <- two(K)
    K.W.times(t, z)

test "abstract weights at a Boolean deduction" =
    expect two(B)
    expect derived(B)
    expect not absorbed(B)

test "abstract weights at a counting deduction" =
    expect two(C) == 2
    expect derived(C) == 2
    expect absorbed(C) == 0
"""


def test_generic_code_over_abstract_weights_runs_in_each_semiring():
    """Mutation caught: an operation folded by the wrong handler gives
    ``two(C) == 1`` (the product) and ``absorbed(C) == 2`` (the sum)."""
    assert _outcomes(STEPS + ABSTRACT, {}) == {
        "abstract weights at a Boolean deduction": "passed",
        "abstract weights at a counting deduction": "passed",
    }


def test_abstract_weights_at_a_log_deduction():
    """The default semiring's weights are log weights: one plus one is log 2,
    and the one weight derived from a fact of weight one is the fact's."""
    source = (
        STEPS
        + ABSTRACT.split("test ")[0]
        + '\ntest "log" =\n'
        + "    expect two(L) == 0.6931471805599453 within 1e-12\n"
        + "    expect derived(L) == 0.0 within 1e-12\n"
    )
    assert _outcomes(source, {}) == {"log": "passed"}


def test_the_label_names_nothing():
    """As in a deduction's header, the bracket's label is a label: the
    weights are ``W`` whatever it reads."""
    source = (
        STEPS
        + "\ndefine two(module K : Deduction[S = std.semiring.Counting] extends Steps) : K.W !{} =\n"
        + "    let o <- K.W.one()\n"
        + "    K.W.plus(o, o)\n"
        + '\ntest "labelled" =\n    expect two(C) == 2\n'
    )
    assert _outcomes(source, {}) == {"labelled": "passed"}


def test_a_bound_passes_its_deduction_on():
    """Generic code passes its parameter to code over a weaker bound."""
    source = (
        STEPS
        + ABSTRACT.split("test ")[0]
        + "define boolean_two(module K : Deduction[W = std.semiring.Boolean] extends Steps) : Bool !{} =\n"
        + "    two(K)\n"
        + '\ntest "passed on" =\n    expect boolean_two(B)\n'
    )
    assert _outcomes(source, {}) == {"passed on": "passed"}


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            "define proved(module K : Deduction extends Steps, x : K.Item) : Bool !{} =\n"
            "    let r <- K.Certificate.search(K.weighted_nil, x, 10, 10, K.SearchOrder.Earliest)\n"
            "    return true\n",
            "exports no 'Certificate': the finite witnesses (Certificate, "
            "CertificatePath, SearchOrder, StructuralPosition, StructuralSubstitution, "
            "WitnessResult and the queries Certificate.search and "
            "Certificate.check) are members of a deduction whose semiring's algebra "
            "is Boolean, and Deduction extends Steps leaves the weights abstract; "
            "bound the parameter by Deduction[W = std.semiring.Boolean] extends Steps",
        ),
        (
            "define proved(module K : Deduction[W = std.semiring.Counting] extends Steps, x : K.Item) : Bool !{} =\n"
            "    let r <- K.Certificate.search(K.weighted_nil, x, 10, 10, K.SearchOrder.Earliest)\n"
            "    return true\n",
            "and Deduction[W = std.semiring.Counting] extends Steps fixes the algebra "
            "Counting on Int; bound the parameter by "
            "Deduction[W = std.semiring.Boolean] extends Steps",
        ),
        (
            "define proved(module K : Deduction[W = std.semiring.Boolean] extends Steps) : Bool !{} =\n"
            "    return true\n"
            '\ntest "x" =\n    expect proved(C)\n',
            "Deduction[W = std.semiring.Boolean] extends Steps takes a deduction "
            "that runs in std.semiring.Boolean, the algebra Boolean on Bool, and "
            "deduction C runs in the algebra Counting on Int",
        ),
        (
            "define two(module K : Deduction extends Steps) : K.W !{} =\n"
            "    K.W.one()\n\n"
            "define boolean_two(module K : Deduction[W = std.semiring.Boolean] extends Steps) : Bool !{} =\n"
            "    return true\n\n"
            "define passed_on(module K : Deduction extends Steps) : Bool !{} =\n"
            "    boolean_two(K)\n"
            '\ntest "x" =\n    expect passed_on(B)\n',
            "Deduction[W = std.semiring.Boolean] extends Steps takes a deduction "
            "that runs in std.semiring.Boolean, and K is known only by "
            "Deduction extends Steps",
        ),
        (
            "define one(module K : Deduction[W : std.semiring.Semiring] extends Steps) : K.W !{} =\n"
            "    K.W.one()\n",
            "a deduction bound fixes the semiring of the deductions it admits by an "
            "instance, [W = I], or leaves their weights abstract",
        ),
        (
            "deduction G[W : std.semiring.Semiring] : Domain -> Domain\n"
            "    extends Steps\n\n"
            "define two(module K : Deduction extends Steps) : Bool !{} =\n"
            "    return true\n"
            '\ntest "x" =\n    expect two(G)\n',
            "deduction G is generic over a semiring theory and runs in no "
            "instance, so it has no weights or queries for code over Deduction "
            "extends Steps to call",
        ),
        (
            "define bad(module K : Deduction[W = std.semiring.Boolean] extends Steps) : K.W !{} =\n"
            "    return 1\n"
            '\ntest "x" =\n    expect bad(B)\n',
            "computation body returns Int, expected Bool",
        ),
        (
            "define bad(module K : Deduction extends Steps) : K.W !{} =\n"
            "    return true\n"
            '\ntest "x" =\n    expect bad(B)\n',
            "computation body returns Bool, expected K.W",
        ),
    ],
    ids=[
        "witness-under-abstract-weights",
        "witness-under-counting",
        "counting-for-boolean",
        "abstract-passed-for-boolean",
        "theory-bracket",
        "generic-deduction",
        "fixed-weights-are-the-carrier",
        "abstract-weights-are-abstract",
    ],
)
def test_a_bound_refuses(source: str, message: str):
    with pytest.raises((ModuleError, QiecDiagnosticError)) as raised:
        _outcomes(STEPS + "\n" + source, {})
    assert message in str(raised.value)


#: A deduction reading its facts with a sentence, and one learning a weight.
READERS = """import std.semiring

object Token : FinSet 2

deduction signature Core
    atoms span, S, permit, accepted, word
    rule finish : span(I, J, S), permit(I) |- accepted(I, J)

deduction G[W = std.semiring.Boolean] : Token -> Token [start=accepted]
    extends Core
    lexicon
        "word" : S = word

deduction L : Token -> Token [start=accepted]
    extends Core
    rule again : span(I, J, S), permit(I) |- accepted(I, J) #[learnable]

define accepting(module K : Deduction extends Core, x : K.Item) : Bool !{} =
    case x
        K.accepted(_, _) =>
            return true
        _ =>
            return false

define listed(module K : Deduction extends Core) : Bool !{} =
    let facts <- K.closure(K.weighted_nil)
    return true
"""


def test_a_lexical_and_a_learned_deduction_match_the_items():
    """The slots of `accepted` hold chart positions in the deduction with a
    lexicon, and items in the one whose facts are its input."""
    source = (
        READERS
        + '\ntest "items" =\n'
        + "    expect accepting(G, G.accepted(0, 1))\n"
        + "    expect accepting(L, L.accepted(L.S, L.S))\n"
    )
    assert _outcomes(source, {}) == {"items": "passed"}


@pytest.mark.parametrize(
    ("deduction", "message"),
    [
        (
            "G",
            "deduction G has a lexicon, so it reads its facts with a sentence and "
            "its query closure takes the tokens first; a deduction bound states "
            "the queries of a deduction that reads its facts alone, so generic "
            "code cannot call closure on G",
        ),
        (
            "L",
            "computation body has effect row !{params : Param}, not declared row !{}",
        ),
    ],
    ids=["lexicon", "learned"],
)
def test_queries_the_bound_does_not_state_are_refused(deduction: str, message: str):
    """A lexical deduction's queries take the tokens first, and a learned
    deduction's carry its parameters' effect: generic code typed against
    the bound's pure queries over facts is refused for either."""
    source = READERS + f'\ntest "queries" =\n    expect listed({deduction})\n'
    with pytest.raises((ModuleError, QiecDiagnosticError)) as raised:
        _outcomes(source, {})
    assert message in str(raised.value)


#: A core whose atoms take the names of the weight sort and of the
#: certificate family, which are types below a deduction.
SHADOWING = """import std.semiring

object Domain : FinSet 1

deduction signature Steps
    atoms need, done, a, W, Certificate
    rule finish : need(a) |- done(a)

deduction B[W = std.semiring.Boolean] : Domain -> Domain
    extends Steps

define is_done(module K : Deduction extends Steps, x : K.Item) : Bool !{} =
    case x
        K.done(K.W) =>
            return true
        _ =>
            return false

define build(module K : Deduction extends Steps) : K.Item !{} =
    return K.done(K.W)
"""


def test_an_atom_named_as_a_provided_family_is_the_atom_where_a_value_is():
    """An atom named as a family below a deduction is the atom wherever a
    value is read, in generic code as in a deduction."""
    source = SHADOWING + '\ntest "atoms" =\n    expect is_done(B, build(B))\n'
    assert _outcomes(source, {}) == {"atoms": "passed"}


def test_a_family_named_as_an_atom_is_stated_by_the_bound():
    """The family keeps its members beside the atom: the weight sort's
    operations, the fact list over it and the queries. Mutation caught: the
    bound withholding a family whose name an atom takes."""
    source = (
        SHADOWING
        + """
define closed(module K : Deduction extends Steps) : Bool !{} =
    let one <- K.W.one()
    let facts = K.weighted_cons(K.need(K.a), one, K.weighted_nil)
    let items <- K.closure(facts)
    return true

test "members" =
    expect closed(B)
"""
    )
    assert _outcomes(source, {}) == {"members": "passed"}


@pytest.mark.parametrize("atom", ["closure", "goals", "weighted_nil"])
def test_an_atom_named_as_a_provided_value_is_refused(atom: str):
    """A provided value and an atom would both be values below the
    deduction, and generic code reaches the value by its name alone, so the
    signature is refused where it declares the atom."""
    source = SHADOWING.replace(
        "atoms need, done, a, W, Certificate", f"atoms need, done, a, {atom}"
    )
    with pytest.raises((ModuleError, QiecDiagnosticError, CompileError)) as raised:
        _outcomes(source + '\ntest "x" =\n    expect true\n', {})
    message = str(raised.value)
    assert (
        f"deduction signature Steps declares {atom!r}, which is the name of" in message
    )
    assert "rename the symbol" in message


def test_the_bound_round_trips_through_the_syntax_tree():
    """A computation's and a functor's parameter keep the bound's bracket."""
    source = (
        STEPS
        + "\ndefine one(module K : Deduction[W = std.semiring.Boolean] extends Steps) : K.W !{} =\n"
        + "    K.W.one()\n"
        + "\nmodule Uses(K : Deduction[W = std.semiring.Counting] extends Steps)\n"
        + "    export define two() : K.W !{} =\n"
        + "        let o <- K.W.one()\n"
        + "        K.W.plus(o, o)\n"
    )
    emitted = module_to_source(parse(source))
    assert "module K : Deduction[W = std.semiring.Boolean] extends Steps" in emitted
    assert (
        "module Uses(K : Deduction[W = std.semiring.Counting] extends Steps)" in emitted
    )
    assert module_to_source(parse(emitted)) == emitted


#: A Boolean deduction naming every member of the interface.
EVERY_MEMBER = """import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms need, done, a
    rule finish : need(X) |- done(X)

define every() : Bool !{} =
    let z <- D.W.zero()
    let o <- D.W.one()
    let p <- D.W.plus(z, o)
    let t <- D.W.times(p, o)
    let facts = D.weighted_cons(D.need(D.a), t, D.weighted_nil)
    let g <- D.goals(facts)
    let c <- D.closure(facts)
    let n <- D.WeightedItems.fold[Int](u -> 0, q -> q[2] + 1, c)
    let r <- D.Certificate.search(facts, D.done(D.a), 10, 10, D.SearchOrder.Earliest)
    case r
        D.WitnessResult.Proved(proof) =>
            let k <- D.Certificate.check(facts, D.done(D.a), proof)
            return true
        _ =>
            return false
"""


def load_text(source: str) -> QiecModule:
    """The checked QIEC module of a source, for reading generated members.

    Parameters
    ----------
    source : str
        The program.

    Returns
    -------
    QiecModule
        Its kernel module.
    """
    module = loads(source).qiec
    assert module is not None
    return module


def _rendered(type_: MemberType, names: dict[str, str]) -> str:
    """A member type as `render_static` renders its reading at a deduction.

    Parameters
    ----------
    type_ : MemberType
        The interface's type.
    names : dict[str, str]
        Each named type's rendering at the deduction.

    Returns
    -------
    str
        The rendering: a type variable by its name, a product as the
        canonical product of its arity, a function with its arrow.
    """
    match type_:
        case NamedMemberType(name=name):
            return names[name]
        case MemberTypeVariable(name=name):
            return name
        case MemberProductType(components=components):
            rendered = ", ".join(_rendered(item, names) for item in components)
            return f"Product{len(components)}[{rendered}]"
        case MemberFunctionType(parameter=parameter, result=result):
            return f"{_rendered(parameter, names)} -> {_rendered(result, names)}"
    raise TypeError(f"unknown member type {type_!r}")


def test_the_generated_members_are_the_interface_statement():
    """Each generated computation has the type binders, parameter and
    result types the interface states, with ``Item``, ``W`` and the
    interface's families read at the deduction; each generated family has
    the stated constructors with the stated fields. Mutation caught: a
    query, an operation or the fold whose statement drifts from its
    generator."""
    module = load_text(EVERY_MEMBER)
    names = {
        "Item": "D.Item",
        WEIGHT_SORT: "Bool",
        "Int": "Int",
        "String": "String",
        "Unit": "Unit",
        **{
            member.name: f"D.{member.name}"
            for member in DEDUCTION_INTERFACE
            if member.kind == "family" and member.name != WEIGHT_SORT
        },
    }
    computations = {item.name: item for item in module.computations}
    constructors = {item.name: item for item in module.constructors}
    for member in DEDUCTION_INTERFACE:
        if member.kind == "computation":
            found = computations[f"D.{member.name}"]
            assert tuple(binder.name for binder in found.telescope) == member.binders
            assert [render_static(item.type) for item in found.parameters] == [
                _rendered(type_, names) for type_ in member.parameters
            ], member.name
            assert render_static(found.type.result) == _rendered(member.result, names)
            assert found.type.effects.entries == ()
        elif member.kind == "constructor":
            found = constructors[f"D.{member.name}"]
            assert [render_static(field.type) for field in found.fields] == [
                _rendered(type_, names) for type_ in member.parameters
            ], member.name
