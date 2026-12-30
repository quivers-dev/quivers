"""A sort that extends an inherited sort, and its embedding.

``G : object extends F`` declares a sort with the constructors of ``F`` and
those the syntax adds. The embedding ``S.G.embed`` is the one homomorphism
from ``F`` that the copies give. The laws below are checked on random terms
with free variables and with binders of a sort that is not extended (``T``)
and of one that is (``F``).
"""

from __future__ import annotations

import random

import pytest

from quivers.dsl import QiecDiagnosticError, loads, module_to_source, parse
from quivers.dsl.ast_nodes import ConstructorDecl, EquationDecl, SortDecl
from quivers.dsl.modules import ModuleError
from quivers.dsl.parser import ParseError
from quivers.dsl.structure_terms import _role
from quivers.program import Program
from quivers.qiec.entries import HostValue, invoke_entry
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.module import QiecModule
from quivers.structural.binding import show
from quivers.structural.families import SignatureFamilies, signature_families
from quivers.structural.signature import Signature, Term, TermArg, bound_var

BASE = """\
syntax A
    sorts
        T : object
        F : object
        P : object
        N : data [type=Int]
    constructors
        C : N -> T
        App : T, T -> T
        Atom : N, T -> F
        Top : F
        Conj : F, F -> F
        Ex : (x : T).F -> F
        Some : (p : F).F -> F
        Asm : F -> P
        Cut : P, (h : P).P -> P
    equations
        unit : Conj(M, Top) ~> M
        spend : Cut(D, h. E) ~> E

"""

EXTENSION = """\
syntax S extends A
    sorts
        G : object extends F
        Q : object extends P
    constructors
        All : (x : T).G -> G
        Gen : (x : T).Q -> Q
        Inst : Q, T -> Q
    equations
        beta : Inst(Gen(x. D[x]), t) ~> D[t]
        assume terminating

"""

FOLDS = """\
deriving (Fold) for A.F
deriving (Fold) for S.G

define size(f : A.F) : Int !{} =
    A.F.fold[Int](atom, top, conj, ex, some, var, f)
where
    define atom(n : Int, t : A.T) : Int !{} =
        return 100 + n
    define top(u : Unit) : Int !{} =
        return 3
    define conj(l : Int, r : Int) : Int !{} =
        return 2 * l + r
    define ex(b : Int) : Int !{} =
        return b + 5
    define some(b : Int) : Int !{} =
        return b + 7
    define var(i : Int) : Int !{} =
        return 40 + i

define sizes(g : S.G) : Int !{} =
    S.G.fold[Int](atom, top, conj, ex, some, var, all, g)
where
    define atom(n : Int, t : A.T) : Int !{} =
        return 100 + n
    define top(u : Unit) : Int !{} =
        return 3
    define conj(l : Int, r : Int) : Int !{} =
        return 2 * l + r
    define ex(b : Int) : Int !{} =
        return b + 5
    define some(b : Int) : Int !{} =
        return b + 7
    define var(i : Int) : Int !{} =
        return 40 + i
    define all(b : Int) : Int !{} =
        return b + 11
"""

COPIES = {"F": "G", "P": "Q"}


def families(program: Program, syntax: str) -> SignatureFamilies:
    """The families of one syntax of a program.

    Parameters
    ----------
    program : Program
        The program.
    syntax : str
        The syntax.

    Returns
    -------
    SignatureFamilies
        Its families.
    """
    assert program.qiec is not None
    return signature_families(program.syntaxes[syntax], program.qiec.module)


def random_term(rng: random.Random, signature: Signature, sort: str, size: int) -> Term:
    """A random term with free variables of each sort that has any.

    Parameters
    ----------
    rng : random.Random
        The generator.
    signature : Signature
        The signature.
    sort : str
        The sort.
    size : int
        The remaining nesting.

    Returns
    -------
    Term
        The term.
    """
    if size <= 0:
        return bound_var(sort, rng.randrange(3))
    options = [c for c in signature.constructors_t if c.codomain == sort]
    chosen = rng.choice([None, *options])
    if chosen is None:
        return bound_var(sort, rng.randrange(3))
    arguments: list[TermArg] = [
        random_term(rng, signature, argument, size - 1)
        if signature.sorts[argument].kind == "object"
        else rng.randrange(4)
        for argument in chosen.domain
    ]
    return Term(op=chosen.name, args=tuple(arguments))


def image(term: Term, signature: Signature, sort: str) -> Term:
    """The embedding of a term, stated apart from the generated one.

    Parameters
    ----------
    term : Term
        A term of the base syntax.
    signature : Signature
        The base syntax.
    sort : str
        The term's sort.

    Returns
    -------
    Term
        The same tree over the copies.
    """
    if term.op == "BoundVar":
        return bound_var(COPIES.get(sort, sort), int(term.args[1]))
    domain = signature.constructors[term.op].domain
    name = f"{COPIES[sort]}.{term.op}" if sort in COPIES else term.op
    return Term(
        op=name,
        args=tuple(
            image(argument, signature, inner)
            if isinstance(argument, Term)
            else argument
            for argument, inner in zip(term.args, domain, strict=True)
        ),
    )


class Extended:
    """The base syntax and its extension in one checked program.

    Parameters
    ----------
    program : Program
        The program.
    """

    def __init__(self, program: Program) -> None:
        assert program.qiec is not None
        self.module: QiecModule = program.qiec
        self.base = families(program, "A")
        self.new = families(program, "S")

    def run(self, name: str, *arguments: HostValue) -> HostValue:
        """The value of a computation of the program.

        Parameters
        ----------
        name : str
            The computation.
        *arguments : HostValue
            Its arguments.

        Returns
        -------
        HostValue
            The result.
        """
        return invoke_entry(self.module, name, arguments).value

    def embedded(self, term: Term, sort: str) -> Term:
        """A term's image under the generated embedding.

        Parameters
        ----------
        term : Term
            A term of an extended sort.
        sort : str
            The extended sort.

        Returns
        -------
        Term
            The image.
        """
        target = COPIES[sort]
        value = self.run(f"S.{target}.embed", self.base.value(term, sort))
        assert isinstance(value, RuntimeConstructor)
        return self.new.term(value, target)


@pytest.fixture(scope="module")
def extended() -> Extended:
    """The two syntaxes with a fold over each, compiled once."""
    return Extended(loads(BASE + EXTENSION + FOLDS))


def terms(extended: Extended, sort: str, count: int, seed: int) -> list[Term]:
    """Random terms of the base syntax, one of each constructor among them."""
    rng = random.Random(seed)
    signature = extended.base.signature
    drawn = [random_term(rng, signature, sort, 4) for _ in range(count)]
    for constructor in signature.constructors_t:
        if constructor.codomain == sort:
            arguments = tuple(
                random_term(rng, signature, inner, 2)
                if signature.sorts[inner].kind == "object"
                else rng.randrange(4)
                for inner in constructor.domain
            )
            drawn.append(Term(op=constructor.name, args=arguments))
    return drawn


@pytest.mark.parametrize("sort", ["F", "P"])
def test_the_embedding_sends_each_constructor_to_its_copy(extended, sort) -> None:
    signature = extended.base.signature
    for term in terms(extended, sort, 30, 1):
        assert extended.embedded(term, sort) == image(term, signature, sort)


@pytest.mark.parametrize("sort", ["F", "P"])
def test_the_embedding_commutes_with_shift_and_substitution(extended, sort) -> None:
    rng = random.Random(2)
    signature = extended.base.signature
    target = COPIES[sort]
    for term in terms(extended, sort, 12, 3):
        for variable in ("T", "F", "P"):
            other = COPIES.get(variable, variable)
            index = rng.randrange(3)
            before = extended.base.value(term, sort)
            after = extended.new.value(image(term, signature, sort), target)
            shifted = extended.run(f"A.{sort}.shift.{variable}", before, index, 2)
            assert extended.embedded(
                extended.base.term(shifted, sort), sort
            ) == extended.new.term(
                extended.run(f"S.{target}.shift.{other}", after, index, 2), target
            )
            value = random_term(rng, signature, variable, 2)
            replaced = extended.run(
                f"A.{sort}.subst.{variable}",
                before,
                index,
                extended.base.value(value, variable),
            )
            assert extended.embedded(
                extended.base.term(replaced, sort), sort
            ) == extended.new.term(
                extended.run(
                    f"S.{target}.subst.{other}",
                    after,
                    index,
                    extended.new.value(image(value, signature, variable), other),
                ),
                target,
            )


def test_the_embedding_is_injective(extended) -> None:
    drawn = {term for sort in ("F",) for term in terms(extended, sort, 60, 4)}
    assert len({extended.embedded(term, "F") for term in drawn}) == len(drawn) > 30


def test_the_extended_fold_agrees_with_the_old_one_on_embedded_terms(extended) -> None:
    for term in terms(extended, "F", 25, 5):
        value = extended.base.value(term, "F")
        image_value = extended.run("S.G.embed", value)
        assert extended.run("sizes", image_value) == extended.run("size", value)


@pytest.mark.parametrize("sort", ["F", "P"])
def test_rewriting_commutes_with_the_embedding(extended, sort) -> None:
    signature = extended.base.signature
    target = COPIES[sort]
    top = Term(op="Top", args=())
    wrap = {
        "F": lambda term: Term(op="Conj", args=(term, top)),
        "P": lambda term: Term(op="Cut", args=(term, Term(op="Asm", args=(top,)))),
    }[sort]
    drawn = [
        wrap(term) if index % 2 else term
        for index, term in enumerate(terms(extended, sort, 40, 6))
    ]
    changed = 0
    for term in drawn:
        value = extended.base.value(term, sort)
        reduced = extended.base.term(extended.run(f"A.{sort}.normalize", value), sort)
        changed += reduced != term
        after = extended.run(
            f"S.{target}.normalize",
            extended.new.value(image(term, signature, sort), target),
        )
        assert extended.new.term(after, target) == image(reduced, signature, sort)
    assert 2 * changed >= len(drawn) - 1 > 40


def test_an_added_rule_over_copies_rewrites_an_embedded_term() -> None:
    """The normal forms part where an added rule has no added constructor."""
    two = "syntax S extends A\n    sorts\n        G : object extends F\n"
    two += "    equations\n        same : G.Conj(M, M) ~> M\n"
    runs = Extended(loads(BASE + two))
    term = Term(op="Conj", args=(bound_var("F", 0), bound_var("F", 0)))
    value = runs.base.value(term, "F")
    kept = runs.run("A.F.normalize", value)
    further = runs.run("S.G.normalize", runs.run("S.G.embed", value))
    assert runs.base.term(kept, "F") == term
    assert runs.new.term(further, "G") == bound_var("G", 0)


def test_an_inherited_equation_holds_of_an_added_term(extended) -> None:
    quantified = Term(op="All", args=(Term(op="G.Top", args=()),))
    term = Term(op="G.Conj", args=(quantified, Term(op="G.Top", args=())))
    value = extended.run("S.G.normalize", extended.new.value(term, "G"))
    assert extended.new.term(value, "G") == quantified


def test_a_name_both_sorts_have_is_read_at_the_expected_sort() -> None:
    program = loads(
        BASE
        + EXTENSION
        + """\
define old(n : Int) : A.F !{} =
    return Conj(Top, Top)

define new(n : Int) : S.G !{} =
    return Conj(Top, All(Top))

define head(g : S.G) : Int !{} =
    case g
        Conj(_, _) =>
            return 1
        All(_) =>
            return 2
        _ =>
            return 0
"""
    )
    runs = Extended(program)
    old, new = runs.run("old", 0), runs.run("new", 0)
    assert runs.base.term(old, "F").op == "Conj"
    assert runs.new.term(new, "G").op == "G.Conj"
    assert runs.run("head", new) == 1


def test_a_sort_can_extend_an_extending_sort() -> None:
    program = loads(
        BASE
        + EXTENSION
        + """\
syntax U extends S
    sorts
        H : object extends G
    constructors
        Box : H -> H
    equations
        assume terminating
"""
    )
    assert program.qiec is not None
    source = Term(op="G.Conj", args=(Term(op="G.Top", args=()), bound_var("G", 1)))
    value = invoke_entry(
        program.qiec, "U.H.embed", (families(program, "S").value(source, "G"),)
    ).value
    assert isinstance(value, RuntimeConstructor)
    assert families(program, "U").term(value, "H") == Term(
        op="H.Conj", args=(Term(op="H.Top", args=()), bound_var("H", 1))
    )


def test_the_declaration_prints_as_it_is_written() -> None:
    module = parse(BASE + EXTENSION)
    assert parse(module_to_source(module)) == module
    assert "G : object extends F" in module_to_source(module)


HEAD = "syntax S extends A\n    sorts\n        G : object extends F\n"
REFUSED = {
    "an ambiguous equation head": (
        HEAD + "    equations\n        two : Conj(M, M) ~> M\n",
        "syntax 'S': 'Conj' is a constructor of the sorts 'F' and 'G', and its place "
        "requires neither; write `F.Conj` or `G.Conj`",
    ),
    "two sorts that extend one": (
        HEAD + "        K : object extends F\n",
        "syntax 'S': sorts 'G' and 'K' both extend 'F', so a copied argument of that "
        "sort has two readings; declare one of them in a syntax of its own",
    ),
    "a sort no extended syntax declares": (
        HEAD.replace("extends F", "extends Z"),
        "syntax 'S': sort 'G' extends 'Z', which is no sort of the syntaxes it extends",
    ),
    "a data sort": (
        HEAD.replace("extends F", "extends N"),
        "syntax 'S': sort 'G' extends 'N', which is of kind 'data' and has no "
        "constructors",
    ),
    "a syntax that extends none": (
        HEAD.replace(" extends A", ""),
        "syntax 'S': sort 'G' extends 'F', and the syntax extends no syntax that "
        "could declare it; write the syntax after its name, as in "
        "`syntax S extends A`",
    ),
    "an added constructor with a copied name": (
        HEAD + "    constructors\n        Conj : G -> G\n",
        "syntax 'S' declares the constructor 'Conj', which it already has from syntax "
        "'A'",
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_an_extension_with_no_one_reading_is_refused(case: str) -> None:
    source, message = REFUSED[case]
    with pytest.raises(ModuleError) as caught:
        loads(BASE + source)
    assert caught.value.diagnostic.code == "syntax-extension"
    assert message in caught.value.diagnostic.message


def test_a_group_extended_in_part_is_refused_with_the_missing_sorts() -> None:
    mutual = """\
syntax A
    sorts
        F : object
        L : object
    constructors
        Any : L -> F
        Nil : L
        Cons : F, L -> L

"""
    with pytest.raises(ModuleError) as caught:
        loads(mutual + HEAD)
    assert (
        "syntax 'S': sort 'G' extends 'F', whose terms and those of 'L' contain each "
        "other and have one fold; extend it too"
    ) in caught.value.diagnostic.message


CONSERVATIVE = "    equations [extension=conservative]\n"
GROWN = HEAD + "    constructors\n        Not : G -> G\n"


def test_an_extension_can_require_that_it_keeps_the_inherited_equality() -> None:
    source = GROWN + CONSERVATIVE + "        twice : Not(Not(M)) ~> M\n"
    program = loads(BASE + source)
    reflection = program.theories["S"].reflection
    assert reflection is not None and reflection.claim is not None
    assert reflection.claim.law.name == "embedding-reflects-equality"
    assert reflection.claim in program.theories["S"].report.claims


def test_an_extension_that_does_not_ask_is_silent() -> None:
    source = GROWN + "    equations\n        two : G.Conj(M, M) ~> M\n"
    reflection = loads(BASE + source).theories["S"].reflection
    assert reflection is not None and reflection.claim is None


UNPROVED = {
    "an added rule over inherited constructors": (
        GROWN + CONSERVATIVE + "        two : G.Conj(M, M) ~> M\n",
        "syntax 'S': the extension is not shown to be conservative: equation 'two' "
        "has no added constructor on its left side, so it may equate inherited terms",
        "two : ",
    ),
    "a law among rules": (
        GROWN
        + "    equations [extension=conservative, cost=size]\n"
        + "        twice : Not(Not(M)) ~> M\n"
        + "        swap : Not(G.Conj(M, N)) = Not(G.Conj(N, M))\n",
        "syntax 'S': the extension is not shown to be conservative: equation 'twice' "
        "has no added constructor on one side, and 'swap' is a law, so the equations "
        "are not all rules whose confluence would settle it",
        "twice : ",
    ),
    "a syntax with no extending sort": (
        "syntax S extends A\n    sorts\n        D : object\n    constructors\n"
        "        Box : F -> D\n        Wrap : D -> D\n"
        + CONSERVATIVE
        + "        twice : Wrap(Wrap(M)) ~> M\n",
        "syntax 'S': `extension=conservative` is a requirement on the sorts that "
        "extend an inherited sort, and the syntax has none",
        "extension=",
    ),
    "another value": (
        GROWN
        + "    equations [extension=free]\n"
        + "        twice : Not(Not(M)) ~> M\n",
        "syntax 'S': the equations option 'extension' takes `conservative`, not 'free'",
        "extension=",
    ),
}


@pytest.mark.parametrize("case", UNPROVED)
def test_a_requirement_that_is_not_established_is_refused_where_it_fails(
    case: str,
) -> None:
    source, message, at = UNPROVED[case]
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(BASE + source)
    assert message in str(caught.value)
    line = next(
        number
        for number, text in enumerate((BASE + source).splitlines(), 1)
        if at in text
    )
    assert caught.value.line == line


def test_a_module_can_name_its_own_function_embed() -> None:
    """The generated member is below the extending sort, where no declaration
    of a module can be, so the two never meet."""
    own = """\
define embed(f : A.F) : S.G !{} =
    S.G.embed(f)
"""
    assert loads(BASE + EXTENSION + own).qiec is not None
    with pytest.raises(ParseError, match="a declaration's name is a single identifier"):
        loads(BASE + EXTENSION + own.replace("define embed", "define S.G.embed"))


DEDUCTION = """
object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms none
    constructor true_ : S.G -> Item [terms=built]
    constructor old : A.F -> Item [terms=built]
    constructor goal : S.G -> Item [terms=built]
    rule left : true_(Conj(M, N)) |- true_(M)
    rule right : true_(Conj(M, N)) |- true_(N)
    rule open : true_(All(x. M[x])) |- true_(M[C(1)])
    rule split : old(Conj(M, N)) |- old(M)

define given(f : A.F) : S.G !{} =
    let g <- S.G.embed(f)
    return All(Conj(g, Atom(3, S.T.var(0))))

define proves(f : A.F, wanted : S.G) : Bool * Bool !{} =
    let start <- given(f)
    let facts = D.weighted_cons(D.true_(start), true, D.weighted_nil)
    let r <- D.Certificate.search(facts, D.true_(wanted), 100, 10000, D.SearchOrder.Earliest)
    let searched <- accepted(r)
    let rows <- D.closure(facts)
    let closed <- derived(rows, wanted)
    return (searched, closed)

define accepted(r : D.WitnessResult) : Bool !{} =
    case r
        D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

define derived(rows : D.WeightedItems, wanted : S.G) : Bool !{} =
    case rows
        D.weighted_nil =>
            return false
        D.weighted_cons(D.true_(g), true, tail) =>
            if g == wanted then
                return true
            else
                derived(tail, wanted)
        D.weighted_cons(_, _, tail) =>
            derived(tail, wanted)
"""


def test_a_deduction_matches_copied_and_added_constructors() -> None:
    """Search and closure agree on the conjuncts of an opened quantifier,
    and neither derives an embedded formula that is no conjunct."""
    runs = Extended(loads("import std.semiring\n\n" + BASE + EXTENSION + DEDUCTION))
    top = Term(op="Top", args=())
    fact = Term(op="Ex", args=(top,))
    given = runs.base.value(fact, "F")
    atom = Term(op="G.Atom", args=(3, Term(op="C", args=(1,))))
    signature = runs.base.signature
    for wanted, expected in (
        (image(fact, signature, "F"), True),
        (atom, True),
        (image(top, signature, "F"), False),
        (Term(op="All", args=(image(top, signature, "F"),)), False),
    ):
        found = runs.run("proves", given, runs.new.value(wanted, "G"))
        assert found == (expected, expected), wanted


def test_what_a_member_copies_is_no_part_of_its_identity() -> None:
    """The structure of an extension is that of the sorts it declares, so
    the record of what each member copies adds nothing to it."""
    for record in (ConstructorDecl, EquationDecl):
        assert _role(record, "copies") == "metadata"
    assert _role(SortDecl, "extends") == "identifier"


NOTATION = """
notation N for S
    both : A " & " B => G.Conj(A, B)
    every : "every " x ". " B => All(x. B)

open notation N

define quoted() : S.G !{} =
    return [| every y. (Ex(x. Top) & Top) |]

define is_both(t : S.G) : Bool !{} =
    case t
        [| $_ & Top |] =>
            return true
        _ =>
            return false

define noted(t : S.G) : String !{} =
    S.G.show(t)
"""


def test_a_quotation_reads_a_shared_name_at_the_sort_of_its_place() -> None:
    runs = Extended(loads(BASE + EXTENSION + NOTATION))
    top = Term(op="G.Top", args=())
    both = Term(op="G.Conj", args=(Term(op="G.Ex", args=(top,)), top))
    quoted = runs.run("quoted")
    assert runs.new.term(quoted, "G") == Term(op="All", args=(both,))
    assert bool(runs.run("is_both", runs.new.value(both, "G")))
    assert not bool(runs.run("is_both", runs.new.value(top, "G")))
    assert runs.run("noted", quoted) == "every x0. (Ex(x1. Top) & Top)"


def test_a_copy_prints_under_the_name_source_writes() -> None:
    """The generated printer and the host's agree, and neither names the sort."""
    runs = Extended(loads(BASE + EXTENSION))
    top = Term(op="G.Top", args=())
    term = Term(op="All", args=(Term(op="G.Conj", args=(top, top)),))
    printed = runs.run("S.G.show", runs.new.value(term, "G"))
    assert printed == show(term, runs.new.signature, naming="level")
    assert printed == "All(x0. Conj(Top, Top))"
