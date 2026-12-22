"""Lambda terms read from the certificates of a Lambek calculus stated once.

The rules of natural deduction for the Lambek calculus are stated once, in a
deduction signature whose items carry formulas in data slots: elimination
and introduction for both slashes and introduction for the product, which
suffice for sequents whose hypotheses have no product. A ``need`` item
demands a proof of a sequent, ``sub`` marks the substructures of a demanded
antecedent, and ``done`` records a proved sequent, so the search is goal
directed and terminates on the subformulas of the query. Four
deductions extend it through views of four theories of the antecedent's
structure: no law (NL), associativity (L), exchange (NLP), and both (LP).
One interpretation per deduction folds a certificate into a lambda term in
de Bruijn notation, together with the tree of hypotheses the term's free
variables index. The structural laws act on that tree, and exchange
permutes the term's free variables, so each law has a clause.

The formulas are stated twice, as a declared family and as the object sort
of a term syntax, and each statement runs the same rules, laws, and
interpretations to the same terms.

The expected terms are those the sequent calculus of a reference
implementation assigns to the same sequents, with its variable for the
hypothesis at position ``i`` of the antecedent written ``Var(i)``, its
lambda annotated with the formula of the bound hypothesis, and its pair as
``Pair``.
"""

import re

import pytest

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.testing.runner import check_module, run_test


PRELUDE = """import std.semiring

object Domain : FinSet 1

family Formula : Type deriving (Eq, Show)
    constructor Atom : Int -> Formula
    constructor Over : Formula * Formula -> Formula
    constructor Under : Formula * Formula -> Formula
    constructor Times : Formula * Formula -> Formula

family Term : Type deriving (Eq, Show)
    constructor Var : Int -> Term
    constructor App : Term * Term -> Term
    constructor Lam : Formula * Term -> Term
    constructor Pair : Term * Term -> Term

family Shape : Type deriving (Eq, Show)
    constructor Leaf : Formula -> Shape
    constructor Node : Shape * Shape -> Shape

family Meaning : Type deriving (Eq, Show)
    constructor Proof : Term * Shape -> Meaning
    constructor Pending : Meaning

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

theory LP
    include L
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature Lambek
    atoms plain, fork, need, sub, done
    constructor hyp : Formula -> Item
    rule demand : need(G, C) |- sub(G)
    rule left_part : sub(fork(plain, X, Y)) |- sub(X)
    rule right_part : sub(fork(plain, X, Y)) |- sub(Y)
    rule axiom : sub(hyp(A)) |- done(hyp(A), A)
    rule over_elim : done(X, Over(A, B)), done(Y, B), sub(fork(plain, X, Y)) |- done(fork(plain, X, Y), A)
    rule under_elim : done(X, B), done(Y, Under(B, A)), sub(fork(plain, X, Y)) |- done(fork(plain, X, Y), A)
    rule over_argument : done(X, Over(A, B)), sub(fork(plain, X, Y)) |- need(Y, B)
    rule under_argument : done(Y, Under(B, A)), sub(fork(plain, X, Y)) |- need(X, B)
    rule over_open : need(G, Over(A, B)) |- need(fork(plain, G, hyp(B)), A)
    rule over_intro : need(G, Over(A, B)), done(fork(plain, G, hyp(B)), A) |- done(G, Over(A, B))
    rule under_open : need(G, Under(B, A)) |- need(fork(plain, hyp(B), G), A)
    rule under_intro : need(G, Under(B, A)), done(fork(plain, hyp(B), G), A) |- done(G, Under(B, A))
    rule times_left : need(fork(plain, X, Y), Times(A, B)) |- need(X, A)
    rule times_right : need(fork(plain, X, Y), Times(A, B)) |- need(Y, B)
    rule times_intro : need(fork(plain, X, Y), Times(A, B)), done(X, A), done(Y, B) |- done(fork(plain, X, Y), Times(A, B))

view nl_view : NL -> Lambek
    Structure => Item
    fork(x, y) => fork(plain, x, y)

view l_view : L -> Lambek
    Structure => Item
    fork(x, y) => fork(plain, x, y)

view nlp_view : NLP -> Lambek
    Structure => Item
    fork(x, y) => fork(plain, x, y)

view lp_view : LP -> Lambek
    Structure => Item
    fork(x, y) => fork(plain, x, y)

deduction DNL[W = std.semiring.Boolean] : Domain -> Domain
    extends Lambek, nl_view

deduction DL[W = std.semiring.Boolean] : Domain -> Domain
    extends Lambek, l_view

deduction DNLP[W = std.semiring.Boolean] : Domain -> Domain
    extends Lambek, nlp_view

deduction DLP[W = std.semiring.Boolean] : Domain -> Domain
    extends Lambek, lp_view

# Free variables at or above depth d, shifted by k.
define shift(t : Term, d : Int, k : Int) : Term !{} =
    case t
        Var(j) =>
            if j >= d then
                return Var(j + k)
            else
                return Var(j)
        App(f, a) =>
            let g <- shift(f, d, k)
            let b <- shift(a, d, k)
            return App(g, b)
        Lam(x, body) =>
            let inner <- shift(body, d + 1, k)
            return Lam(x, inner)
        Pair(p, q) =>
            let l <- shift(p, d, k)
            let r <- shift(q, d, k)
            return Pair(l, r)

# Bind free variable n, the last hypothesis, under a new lambda at depth d.
define abstract(t : Term, d : Int, n : Int) : Term !{} =
    case t
        Var(j) =>
            if j < d then
                return Var(j)
            else
                if j - d == n then
                    return Var(d)
                else
                    return Var(j + 1)
        App(f, a) =>
            let g <- abstract(f, d, n)
            let b <- abstract(a, d, n)
            return App(g, b)
        Lam(x, body) =>
            let inner <- abstract(body, d + 1, n)
            return Lam(x, inner)
        Pair(p, q) =>
            let l <- abstract(p, d, n)
            let r <- abstract(q, d, n)
            return Pair(l, r)

# Swap the blocks [o, o + m) and [o + m, o + m + n) of free variables.
define swap(t : Term, d : Int, o : Int, m : Int, n : Int) : Term !{} =
    case t
        Var(j) =>
            if j < d + o then
                return Var(j)
            else
                if j < d + o + m then
                    return Var(j + n)
                else
                    if j < d + o + m + n then
                        return Var(j - m)
                    else
                        return Var(j)
        App(f, a) =>
            let g <- swap(f, d, o, m, n)
            let b <- swap(a, d, o, m, n)
            return App(g, b)
        Lam(x, body) =>
            let inner <- swap(body, d + 1, o, m, n)
            return Lam(x, inner)
        Pair(p, q) =>
            let l <- swap(p, d, o, m, n)
            let r <- swap(q, d, o, m, n)
            return Pair(l, r)

define size(s : Shape) : Int !{} =
    case s
        Leaf(_) =>
            return 1
        Node(l, r) =>
            let a <- size(l)
            let b <- size(r)
            return a + b

define pending0() : Meaning !{} =
    return Pending

define pending1(a : Meaning) : Meaning !{} =
    return Pending

define pending2(a : Meaning, b : Meaning) : Meaning !{} =
    return Pending

define hypothesis(a : Formula, s : Meaning) : Meaning !{} =
    return Proof(Var(0), Leaf(a))

define over_elim(f : Meaning, x : Meaning, s : Meaning) : Meaning !{} =
    case f
        Proof(t, l) =>
            case x
                Proof(u, r) =>
                    let n <- size(l)
                    let v <- shift(u, 0, n)
                    return Proof(App(t, v), Node(l, r))
                Pending =>
                    return Pending
        Pending =>
            return Pending

define under_elim(x : Meaning, f : Meaning, s : Meaning) : Meaning !{} =
    case x
        Proof(u, l) =>
            case f
                Proof(t, r) =>
                    let n <- size(l)
                    let g <- shift(t, 0, n)
                    return Proof(App(g, u), Node(l, r))
                Pending =>
                    return Pending
        Pending =>
            return Pending

define over_intro(g : Meaning, body : Meaning) : Meaning !{} =
    case body
        Proof(t, Node(l, Leaf(b))) =>
            let n <- size(l)
            let u <- abstract(t, 0, n)
            return Proof(Lam(b, u), l)
        _ =>
            return Pending

define under_intro(g : Meaning, body : Meaning) : Meaning !{} =
    case body
        Proof(t, Node(Leaf(b), r)) =>
            return Proof(Lam(b, t), r)
        _ =>
            return Pending

define times_intro(g : Meaning, x : Meaning, y : Meaning) : Meaning !{} =
    case x
        Proof(t, l) =>
            case y
                Proof(u, r) =>
                    let n <- size(l)
                    let v <- shift(u, 0, n)
                    return Proof(Pair(t, v), Node(l, r))
                Pending =>
                    return Pending
        Pending =>
            return Pending

define unchanged(value : Meaning) : Meaning !{} =
    return value

family Path : Type deriving (Eq, Show)
    constructor Here : Path
    constructor Down : Int * Path -> Path

# Exchange at a path below a fork: swap its sisters, and their blocks of
# free variables, which begin at offset o.
define swap_at(t : Term, s : Shape, path : Path, o : Int) : Meaning !{} =
    case (path, s)
        (Here, Node(l, r)) =>
            let m <- size(l)
            let n <- size(r)
            let u <- swap(t, 0, o, m, n)
            return Proof(u, Node(r, l))
        (Down(1, rest), Node(l, r)) =>
            let inner <- swap_at(t, l, rest, o)
            case inner
                Proof(u, l2) =>
                    return Proof(u, Node(l2, r))
                Pending =>
                    return Pending
        (Down(2, rest), Node(l, r)) =>
            let m <- size(l)
            let inner <- swap_at(t, r, rest, o + m)
            case inner
                Proof(u, r2) =>
                    return Proof(u, Node(l, r2))
                Pending =>
                    return Pending
        _ =>
            return Pending

# Association at a path below a fork rebrackets the tree; the order of the
# hypotheses, and so the term, is unchanged.
define associate_at(forward : Bool, s : Shape, path : Path) : Shape !{} =
    case (path, s)
        (Here, Node(Node(x, y), z)) =>
            if forward then
                return Node(x, Node(y, z))
            else
                return s
        (Here, Node(x, Node(y, z))) =>
            if forward then
                return s
            else
                return Node(Node(x, y), z)
        (Down(1, rest), Node(l, r)) =>
            let l2 <- associate_at(forward, l, rest)
            return Node(l2, r)
        (Down(2, rest), Node(l, r)) =>
            let r2 <- associate_at(forward, r, rest)
            return Node(l, r2)
        _ =>
            return s

# A step on done(S, F) is at [0, 0, ...]: the item, then its structure.
define exchanged(value : Meaning, path : Path) : Meaning !{} =
    case (value, path)
        (Proof(t, s), Down(0, Down(0, inner))) =>
            swap_at(t, s, inner, 0)
        _ =>
            return value

define associated(value : Meaning, direction : String, path : Path) : Meaning !{} =
    case (value, path)
        (Proof(t, s), Down(0, Down(0, inner))) =>
            let s2 <- associate_at(direction == "forward", s, inner)
            return Proof(t, s2)
        _ =>
            return value

define formula_at(s : Shape, i : Int) : Formula !{} =
    case s
        Leaf(f) =>
            return f
        Node(l, r) =>
            let m <- size(l)
            if i < m then
                formula_at(l, i)
            else
                formula_at(r, i - m)

define index_of(s : Shape, f : Formula) : Int !{} =
    case s
        Leaf(g) =>
            if g == f then
                return 0
            else
                return -1000
        Node(l, r) =>
            let i <- index_of(l, f)
            if i >= 0 then
                return i
            else
                let m <- size(l)
                let j <- index_of(r, f)
                return m + j

# Rename the free variables of a term over the hypotheses of one tree to
# those of another with the same, distinct, hypotheses.
define relabel(t : Term, d : Int, from : Shape, to : Shape) : Term !{} =
    case t
        Var(j) =>
            if j < d then
                return Var(j)
            else
                let f <- formula_at(from, j - d)
                let k <- index_of(to, f)
                return Var(k + d)
        App(f, a) =>
            let g <- relabel(f, d, from, to)
            let b <- relabel(a, d, from, to)
            return App(g, b)
        Lam(x, body) =>
            let inner <- relabel(body, d + 1, from, to)
            return Lam(x, inner)
        Pair(p, q) =>
            let l <- relabel(p, d, from, to)
            let r <- relabel(q, d, from, to)
            return Pair(l, r)
"""

GLUE = """
define NAME_path(p : D.StructuralPosition) : Path !{} =
    case p
        D.StructuralPosition.end =>
            return Here
        D.StructuralPosition.next(i, rest) =>
            let tail <- NAME_path(rest)
            return Down(i, tail)

define NAME_exchange(v : Meaning, d : String, s : D.StructuralSubstitution, p : D.StructuralPosition) : Meaning !{} =
    let path <- NAME_path(p)
    exchanged(v, path)

define NAME_associate(v : Meaning, d : String, s : D.StructuralSubstitution, p : D.StructuralPosition) : Meaning !{} =
    let path <- NAME_path(p)
    associated(v, d, path)
"""

PLAIN = """
define NAME_item(s : Shape) : D.Item !{} =
    case s
        Leaf(f) =>
            return D.hyp(f)
        Node(l, r) =>
            let x <- NAME_item(l)
            let y <- NAME_item(r)
            return D.fork(D.plain, x, y)

# The term of the certificate search finds for the sequent, over the
# hypotheses of the antecedent in the order written.
define NAME(s : Shape, c : Formula) : Term !{} =
    let g <- NAME_item(s)
    let facts = D.weighted_cons(D.need(g, c), true, D.weighted_nil)
    let result <- D.Certificate.search(facts, D.done(g, c), 10000, 1000000)
    case result
        D.WitnessResult.Proved(proof) =>
            let meaning <- NAME_meaning(proof)
            case meaning
                Proof(t, found) =>
                    relabel(t, 0, found, s)
                Pending =>
                    return Var(-2)
        _ =>
            return Var(-1)
"""

LAWS = {
    "DNL": (),
    "DL": ("associate",),
    "DNLP": ("exchange",),
    "DLP": ("associate", "exchange"),
}


def interpretation(name: str, deduction: str, laws: str) -> str:
    """The interpretation of one deduction's certificates as lambda terms.

    Parameters
    ----------
    name : str
        The interpretation's name.
    deduction : str
        The deduction it reads.
    laws : str
        Its clauses for the deduction's structural laws.

    Returns
    -------
    str
        The declaration.
    """
    return f"""
interpret {name} : {deduction} -> Meaning
    rule demand = pending1
    rule left_part = pending1
    rule right_part = pending1
    rule axiom = hypothesis
    rule over_elim = over_elim
    rule under_elim = under_elim
    rule over_argument = pending2
    rule under_argument = pending2
    rule over_open = pending1
    rule over_intro = over_intro
    rule under_open = pending1
    rule under_intro = under_intro
    rule times_left = pending1
    rule times_right = pending1
    rule times_intro = times_intro
    axiom fact = pending0
{laws}"""


def deduction(name: str) -> str:
    """The interpretation and query of one of the four deductions.

    Parameters
    ----------
    name : str
        The deduction: ``DNL``, ``DL``, ``DNLP`` or ``DLP``.

    Returns
    -------
    str
        Its interpretation as terms, with a clause per structural law, and
        ``term_NAME(antecedent, goal)``.
    """
    short = name.lower()
    laws = "".join(f"    rule {law} = {short}_{law}\n" for law in LAWS[name])
    glue = GLUE if LAWS[name] else ""
    return (
        interpretation(f"{short}_meaning", name, laws)
        + (glue + PLAIN).replace("NAME", short).replace("D.", f"{name}.")
    ).replace(f"define {short}(", f"define term_{short}(")


SOURCE = (
    PRELUDE
    + "".join(map(deduction, LAWS))
    + """
define a() : Formula !{} =
    return Atom(0)

define b() : Formula !{} =
    return Atom(1)

define c() : Formula !{} =
    return Atom(2)

test "application is application in either direction" =
    let a = Atom(0)
    let b = Atom(1)
    expect term_dnl(Node(Leaf(Over(a, b)), Leaf(b)), a) == App(Var(0), Var(1))
    expect term_dnl(Node(Leaf(b), Leaf(Under(b, a))), a) == App(Var(1), Var(0))

test "lifting abstracts" =
    let a = Atom(0)
    let b = Atom(1)
    expect term_dnl(Leaf(a), Over(b, Under(a, b))) == Lam(Under(a, b), App(Var(0), Var(1)))

test "composition shifts under the binder" =
    let a = Atom(0)
    let b = Atom(1)
    let c = Atom(2)
    let forward = Node(Leaf(Over(a, b)), Leaf(Over(b, c)))
    expect term_dl(forward, Over(a, c)) == Lam(c, App(Var(1), App(Var(2), Var(0))))
    let backward = Node(Leaf(Under(c, b)), Leaf(Under(b, a)))
    expect term_dl(backward, Under(c, a)) == Lam(c, App(Var(2), App(Var(1), Var(0))))

test "exchange permutes the hypotheses' variables" =
    let a = Atom(0)
    let b = Atom(1)
    expect term_dnlp(Node(Leaf(b), Leaf(Over(a, b))), a) == App(Var(1), Var(0))
    expect term_dnlp(Leaf(Under(b, a)), Over(a, b)) == Lam(b, App(Var(1), Var(0)))

test "association and exchange together" =
    let a = Atom(0)
    let b = Atom(1)
    let c = Atom(2)
    let g = Node(Leaf(Over(b, c)), Node(Leaf(c), Leaf(Over(a, b))))
    expect term_dlp(g, a) == App(Var(2), App(Var(0), Var(1)))
    let h = Node(Leaf(Over(a, b)), Leaf(Over(b, c)))
    expect term_dlp(h, Under(c, a)) == Lam(c, App(Var(1), App(Var(2), Var(0))))

test "products are pairs" =
    let a = Atom(0)
    let b = Atom(1)
    expect term_dnl(Node(Leaf(a), Leaf(b)), Times(a, b)) == Pair(Var(0), Var(1))
    expect term_dnlp(Node(Leaf(a), Leaf(b)), Times(b, a)) == Pair(Var(1), Var(0))
    expect term_dnl(Node(Leaf(a), Leaf(b)), Times(b, a)) == Var(-1)
"""
)


FAMILY = """family Formula : Type deriving (Eq, Show)
    constructor Atom : Int -> Formula
    constructor Over : Formula * Formula -> Formula
    constructor Under : Formula * Formula -> Formula
    constructor Times : Formula * Formula -> Formula
"""

SYNTAX = """syntax Cat
    sorts
        Formula : object
        Name : data
    constructors
        Atom : Name -> Formula
        Over : Formula, Formula -> Formula
        Under : Formula, Formula -> Formula
        Times : Formula, Formula -> Formula
"""


def _over_syntax(source: str) -> str:
    """The source with its formulas the object sort of a term syntax.

    Parameters
    ----------
    source : str
        A source over the family ``Formula``.

    Returns
    -------
    str
        The same source over ``Cat.Formula``, whose atoms are named by
        strings.
    """
    assert FAMILY in source
    marked = source.replace(FAMILY, "@@SYNTAX@@")
    marked = re.sub(r"(?<![.\w])Formula\b", "Cat.Formula", marked)
    marked = re.sub(r"Atom\((\d)\)", r'Atom("p\1")', marked)
    return marked.replace("@@SYNTAX@@", SYNTAX)


SOURCES = {"family": SOURCE, "syntax": _over_syntax(SOURCE)}


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome in a source, by title."""
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return {
        test.name: run_test(checked, test).status for test in expansion.module.tests
    }


@pytest.mark.parametrize("language", sorted(SOURCES))
def test_lambda_terms_are_read_from_certificates(language: str):
    assert _outcomes(SOURCES[language]) == dict.fromkeys(
        (
            "application is application in either direction",
            "lifting abstracts",
            "composition shifts under the binder",
            "exchange permutes the hypotheses' variables",
            "association and exchange together",
            "products are pairs",
        ),
        "passed",
    )


@pytest.mark.parametrize(
    ("clause", "failing"),
    (
        (
            "    rule exchange = dnlp_exchange\n",
            ("exchange permutes the hypotheses' variables",),
        ),
        (
            "    rule associate = dl_associate\n",
            ("composition shifts under the binder",),
        ),
        ("    rule exchange = dlp_exchange\n", ("association and exchange together",)),
    ),
)
@pytest.mark.parametrize("language", sorted(SOURCES))
def test_a_law_read_as_the_identity_gives_other_terms(
    clause: str, failing: tuple[str, ...], language: str
):
    """Mutation caught: a structural step left out of the term."""
    source = SOURCES[language]
    assert clause in source
    law = clause.split("=")[0]
    outcomes = _outcomes(source.replace(clause, law + "= unchanged\n"))
    assert {name for name, status in outcomes.items() if status != "passed"} == set(
        failing
    )
