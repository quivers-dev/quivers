"""A syntax that extends others has their sorts, and shares their types.

The property tests compare an extension with the single syntax that
declares every member at once: the generated operations, the equality, the
printed form and the deductions of the two agree on every term.
"""

from __future__ import annotations

import random

import pytest

from quivers.dsl import QiecDiagnosticError, loads, module_to_source, parse
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.modules import ModuleError
from quivers.program import Program
from quivers.qiec.entries import invoke_entry
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.execution import run_named
from quivers.qiec.module import QiecModule
from quivers.structural.families import SignatureFamilies, signature_families
from quivers.structural.signature import Signature, Term, TermArg, bound_var

FORMULAS = """\
export syntax FirstOrder
    sorts
        Term : object
        Formula : object
        Name : data [type=String]
    constructors
        Const : Name -> Term
        Pred : Name, Term -> Formula
        And : Formula, Formula -> Formula
        Forall : (x : Term).Formula -> Formula

export define sample() : FirstOrder.Formula !{} =
    return Forall(Pred("p", FirstOrder.Term.var(0)))
"""

PROOFS = """\
import formulas as L

export syntax Proofs extends L.FirstOrder
    sorts
        Derivation : object
    constructors
        Assumed : Formula -> Derivation
        Implication : Formula, (h : Derivation).Derivation -> Derivation
        Generalize : (x : Term).Derivation -> Derivation
        Unpack : Derivation, (x : Term, h : Derivation).Derivation -> Derivation

export define general() : Proofs.Derivation !{} =
    let body <- L.sample()
    return Generalize(Assumed(body))

export define instance(t : L.FirstOrder.Term, p : Proofs.Formula) : Proofs.Formula !{} =
    case p
        L.Forall(b) =>
            return b
        other =>
            return other
"""


def program(root: str, **modules: str) -> Program:
    """Compile a root module with the modules it imports.

    Parameters
    ----------
    root : str
        The root's source.
    **modules : str
        Each importable module's source.

    Returns
    -------
    Program
        The program.
    """
    return loads(root, modules=modules)


def compiled(source: Program, syntax: str) -> tuple[QiecModule, SignatureFamilies]:
    """A program's module and the families of one of its syntaxes.

    Parameters
    ----------
    source : Program
        The program.
    syntax : str
        The syntax.

    Returns
    -------
    tuple of QiecModule and SignatureFamilies
        The two.
    """
    module = source.qiec
    assert module is not None
    return module, signature_families(source.syntaxes[syntax], module.module)


def refusal(root: str, **modules: str) -> ModuleError:
    """The refusal of a program.

    Parameters
    ----------
    root : str
        The root's source.
    **modules : str
        Each importable module's source.

    Returns
    -------
    ModuleError
        The error, whose code is that of a syntax extension.
    """
    with pytest.raises(ModuleError) as caught:
        program(root, **modules)
    assert caught.value.diagnostic.code == "syntax-extension"
    return caught.value


def test_a_term_of_an_extended_syntax_is_a_term_of_the_extension() -> None:
    """The imported module builds a formula, and the extension takes it."""
    source = program(PROOFS, formulas=FORMULAS)
    module, families = compiled(source, "Proofs")
    built = run_named(module, "general", ()).value
    assert isinstance(built, RuntimeConstructor)
    host = families.term(built, "Derivation")
    predicate = Term(op="formulas:Pred", args=("p", bound_var("Term", 0)))
    formula = Term(op="formulas:Forall", args=(predicate,))
    assumed = Term(op="Assumed", args=(formula,))
    assert host == Term(op="Generalize", args=(assumed,))
    _, base = compiled(source, "formulas:FirstOrder")
    sample = run_named(module, "formulas:sample", ()).value
    assert isinstance(sample, RuntimeConstructor)
    assert families.value(base.term(sample, "Formula"), "Formula") == sample
    assert base.families["Formula"] == families.families["Formula"]


def test_a_type_is_named_through_the_syntax_or_its_extension() -> None:
    """``Proofs.Formula`` and ``Proofs.Term.var`` are the names the extended
    syntax gives, in a type, an expression and a pattern."""
    source = program(
        PROOFS
        + """
define again(p : Proofs.Formula) : L.FirstOrder.Formula !{} =
    return L.Forall(p)

define variable() : L.FirstOrder.Term !{} =
    return Proofs.Term.var(3)

define position(t : L.FirstOrder.Term) : Int !{} =
    case t
        Proofs.Term.var(i) =>
            return i
        other =>
            return 0 - 1

define go() : Int !{} =
    let t <- variable()
    position(t)
""",
        formulas=FORMULAS,
    )
    assert int(source.run("go").value) == 3


ONE = """\
syntax A
    sorts
        T : object
        F : object
        N : data [type=Int]
    constructors
        C : N -> T
        P : T, T -> F
        All : (x : T).F -> F

"""
TWO = """\
syntax S extends A
    sorts
        D : object
        H : index
    constructors
        Use : H -> D
        Asm : F -> D
        Imp : F, (d : D).D -> D
        Gen : (x : T).D -> D
        Open : D, (x : T, h : H).D -> D
"""
MERGED = """\
syntax S
    sorts
        T : object
        F : object
        N : data [type=Int]
        D : object
        H : index
    constructors
        C : N -> T
        P : T, T -> F
        All : (x : T).F -> F
        Use : H -> D
        Asm : F -> D
        Imp : F, (d : D).D -> D
        Gen : (x : T).D -> D
        Open : D, (x : T, h : H).D -> D
"""


def term(
    rng: random.Random, signature: Signature, sort: str, size: int, free: int = 3
) -> Term:
    """A random term whose variables of each sort are numbered below a bound.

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
    free : int
        The bound.

    Returns
    -------
    Term
        The term.
    """
    if size <= 0 or rng.random() < 0.2:
        if sort == "F":
            leaves = (bound_var("T", rng.randrange(free)), Term(op="C", args=(1,)))
            return Term(op="P", args=leaves)
        return bound_var(sort, rng.randrange(free))
    chosen = rng.choice([c for c in signature.constructors_t if c.codomain == sort])
    arguments: list[TermArg] = [
        term(rng, signature, argument, size - 1, free)
        if signature.sorts[argument].kind == "object"
        else rng.randrange(free)
        for argument in chosen.domain
    ]
    return Term(op=chosen.name, args=tuple(arguments))


def test_the_generated_operations_are_those_of_the_merged_syntax() -> None:
    """Every operation generated for the extension computes what the one of
    the single declaration does, on terms of its own and inherited sorts."""
    extended, families = compiled(program(ONE + TWO), "S")
    merged, single = compiled(program(MERGED), "S")
    signature = single.signature
    assert set(families.signature.sorts) == set(signature.sorts)
    assert set(families.signature.constructors) == set(signature.constructors)
    rng = random.Random(20261224)

    def agree(name: str, sorts: tuple[str, ...], result: str | None, *rest) -> None:
        terms = [term(rng, signature, sort, 4) for sort in sorts]
        found = []
        for module, reader in ((extended, families), (merged, single)):
            arguments = [reader.value(t, s) for t, s in zip(terms, sorts, strict=True)]
            head, tail = arguments[:1], arguments[1:]
            value = invoke_entry(module, name, (*head, *rest, *tail)).value
            if result is not None:
                assert isinstance(value, RuntimeConstructor)
                found.append(reader.term(value, result))
            else:
                found.append(value)
        assert found[0] == found[1], (name, terms)

    for _ in range(12):
        for sort in ("T", "F", "D"):
            agree(f"S.{sort}.show", (sort,), None)
            agree(f"S.{sort}.eq", (sort, sort), None)
            for variable in ("T", "D", "H"):
                index = rng.randrange(3)
                agree(f"S.{sort}.shift.{variable}", (sort,), sort, index, 2)
                agree(f"S.{sort}.occurs.{variable}", (sort,), None, index)
            for variable in ("T", "D"):
                index = rng.randrange(3)
                agree(f"S.{sort}.subst.{variable}", (sort, variable), sort, index)


CLASHES = {
    "constructor": (
        TWO + "        All : F -> D\n",
        "syntax 'S' declares the constructor 'All', which it already has from "
        "syntax 'A'",
        "the constructor 'All' of 'A' is declared at <source>:9:8",
        (21, 8),
    ),
    "sort": (
        TWO.replace("        D : object\n", "        D : object\n        F : object\n"),
        "syntax 'S' declares the sort 'F', which it already has from syntax 'A'",
        "the sort 'F' of 'A' is declared at <source>:4:8",
        (14, 8),
    ),
}


@pytest.mark.parametrize("form", sorted(CLASHES))
def test_a_name_an_extended_syntax_has_is_refused_with_both_places(form: str) -> None:
    extension, message, place, where = CLASHES[form]
    diagnostic = refusal(ONE + extension).diagnostic
    assert diagnostic.message == f"{message}; {place}"
    assert (diagnostic.location.line, diagnostic.location.column) == where
    assert len(diagnostic.related) == 1


def test_a_clash_with_an_imported_syntax_names_its_file() -> None:
    clashing = PROOFS.replace(
        "        Assumed : Formula -> Derivation\n",
        "        Assumed : Formula -> Derivation\n        Forall : Formula -> Derivation\n",
    )
    diagnostic = refusal(clashing, formulas=FORMULAS).diagnostic
    assert diagnostic.location.render() == "<source>:8:8"
    (related,) = diagnostic.related
    assert (related.line, related.column) == (10, 8)
    assert related.file != "<source>"
    assert diagnostic.message.endswith(f"is declared at {related.render()}")


def test_two_extended_syntaxes_with_one_name_are_refused_with_both_places() -> None:
    other = (
        "syntax B\n    sorts\n        G : object\n    constructors\n        All : G\n\n"
    )
    both = "syntax S extends A, B\n    sorts\n        D : object\n"
    diagnostic = refusal(ONE + other + both).diagnostic
    assert "has two constructors 'All'" in diagnostic.message
    assert [item.line for item in diagnostic.related] == [9, 15]


def test_a_shared_syntax_is_kept_once() -> None:
    """``L`` and ``R`` both extend ``A``, and ``S`` extends both."""
    source = program(
        ONE
        + """\
syntax L extends A
    sorts
        X : object
    constructors
        InL : F -> X

syntax R extends A
    sorts
        Y : object
    constructors
        InR : F -> Y

syntax S extends L, R
    sorts
        Z : object
    constructors
        Pair : X, Y -> Z

define both(f : L.F) : S.Z !{} =
    return Pair(InL(f), InR(f))
"""
    )
    signature = source.syntaxes["S"]
    assert [s.name for s in signature.sorts_t] == ["T", "F", "N", "X", "Y", "Z"]
    assert {s: signature.owner(s) for s in signature.sorts} == {
        "T": "A",
        "F": "A",
        "N": "A",
        "X": "L",
        "Y": "R",
        "Z": "S",
    }
    module, families = compiled(source, "S")
    formula = Term(op="All", args=(Term(op="P", args=(bound_var("T", 0),) * 2),))
    value = invoke_entry(module, "both", (families.value(formula, "F"),)).value
    assert isinstance(value, RuntimeConstructor)
    left, right = Term(op="InL", args=(formula,)), Term(op="InR", args=(formula,))
    assert families.term(value, "Z") == Term(op="Pair", args=(left, right))


ADDITIONS = {
    "a constructor": (
        "syntax S extends A\n    constructors\n        Not : F -> F\n",
        "syntax 'S': constructor 'Not' builds a term of the sort 'F' of syntax "
        "'A', and a term of an inherited sort is a term of the syntax that declares "
        "the sort; declare the constructor in 'A', or give syntax 'S' a sort of its "
        "own with a constructor that takes 'F'",
        (13, 8),
    ),
    "variables": (
        "syntax S extends A\n    sorts\n        D : object\n    constructors\n"
        "        With : (f : F).D -> D\n",
        "syntax 'S': constructor 'With' binds 'f' of the sort 'F' of syntax 'A', "
        "which has no variables: no constructor of 'A' binds one, and a term of an "
        "inherited sort is a term of the syntax that declares the sort; bind 'F' in "
        "a constructor of 'A', or give syntax 'S' a sort of its own with a "
        "constructor that takes 'F', and bind that sort",
        (15, 8),
    ),
    "an equation": (
        "syntax S extends A\n    sorts\n        D : object\n    constructors\n"
        "        Asm : F -> D\n    equations\n        e : All(x. P(M, N)) = P(M, N)\n",
        "syntax 'S': equation 'e' equates terms of the sort 'F' of syntax 'A', "
        "whose values have one equality wherever they are used; state the equation "
        "in 'A', or give syntax 'S' a sort of its own with a constructor that takes "
        "'F', and equate terms of that sort",
        (17, 8),
    ),
}


@pytest.mark.parametrize("addition", sorted(ADDITIONS))
def test_an_inherited_sort_is_left_as_it_is(addition: str) -> None:
    extension, message, where = ADDITIONS[addition]
    diagnostic = refusal(ONE + extension).diagnostic
    place = "the sort 'F' of 'A' is declared at <source>:4:8"
    assert diagnostic.message == f"{message}; {place}"
    assert (diagnostic.location.line, diagnostic.location.column) == where
    assert len(diagnostic.related) == 1


def test_a_syntax_that_extends_itself_is_refused() -> None:
    source = (
        "syntax A extends B\n    sorts\n        T : object\n\n"
        "syntax B extends A\n    sorts\n        U : object\n"
    )
    assert "'A' extends 'B' extends 'A'" in refusal(source).diagnostic.message


def test_an_extended_name_that_is_no_syntax_is_refused() -> None:
    source = (
        "object X : FinSet 2\n\nsyntax B extends X\n    sorts\n        U : object\n"
    )
    assert "extends 'X', which names no syntax" in refusal(source).diagnostic.message


REWRITTEN = (
    ONE
    + """\
syntax S extends A
    sorts
        D : object
    constructors
        Asm : F -> D
        Gen : (x : T).D -> D
        Spec : D, T -> D
    equations
        beta : Spec(Gen(x. M[x]), t) ~> M[t]
        drop : Spec(Asm(All(x. F[x])), t) ~> Asm(F[t])
        assume terminating

syntax U extends S
    sorts
        E : object
    constructors
        Done : D -> E
"""
)


def test_an_extension_has_the_equations_it_inherits() -> None:
    """``drop`` of ``S`` mentions constructors of ``A``, and ``U``, which
    states no equation, normalizes by those of ``S``."""
    module, families = compiled(program(REWRITTEN), "U")
    leaf = Term(op="P", args=(bound_var("T", 0), bound_var("T", 1)))
    con = Term(op="C", args=(7,))
    fact = Term(op="Asm", args=(Term(op="All", args=(leaf,)),))
    done = Term(op="Done", args=(Term(op="Spec", args=(fact, con)),))
    value = invoke_entry(module, "U.E.normalize", (families.value(done, "E"),)).value
    assert isinstance(value, RuntimeConstructor)
    reduced = Term(op="Asm", args=(Term(op="P", args=(con, bound_var("T", 0))),))
    assert families.term(value, "E") == Term(op="Done", args=(reduced,))


SLOT = """
object Domain : FinSet 1

import std.semiring

deduction G[W = std.semiring.Boolean] : Domain -> Domain
    constructor holds : {type} -> Item{option}
    rule same : holds(D) |- holds(D)
"""


def test_a_slot_reads_the_equations_of_the_whole_syntax() -> None:
    """A term of ``U.E`` holds terms of ``S.D``, on which an equation acts;
    a term of the inherited ``A.F`` holds none."""
    imports, body = SLOT.split("import std.semiring\n")
    header = "import std.semiring\n" + imports
    program(header + REWRITTEN + body.format(type="U.F", option=""))
    with pytest.raises((CompileError, QiecDiagnosticError)) as caught:
        program(header + REWRITTEN + body.format(type="U.E", option=""))
    assert "contain terms of S.D, on which an equation" in str(caught.value)
    program(header + REWRITTEN + body.format(type="U.E", option=" [terms=normalized]"))


DEDUCTION = """
import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain
    constructor red : S.D -> Item
    constructor got : S.D -> Item
    rule beta : red(Imp(Q, d. Gen(x. M[x, d]))) |- got(Gen(x. Imp(Q, d. M[x, d])))
    rule inside : red(Asm(All(x. R[x]))) |- got(Gen(x. Asm(R[x])))

define proved(p : S.D, q : S.D) : Bool !{} =
    let facts = G.weighted_cons(G.red(p), true, G.weighted_nil)
    let result <- G.Certificate.search(facts, G.got(q), 50, 10000, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(proof) =>
            let checked <- G.Certificate.check(facts, G.got(q), proof)
            case checked
                G.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false
"""


def test_a_rule_binds_through_inherited_and_own_constructors() -> None:
    """A deduction over the extension decides what it does over the merged
    syntax, exchanging a binder of an inherited sort with one of its own."""
    start = DEDUCTION.index("object Domain")
    imports, rest = DEDUCTION[:start], DEDUCTION[start:]
    rng = random.Random(7)
    sources = [imports + ONE + TWO + rest, imports + MERGED + rest]
    readers = [compiled(program(source), "S") for source in sources]
    signature = readers[1][1].signature
    for _ in range(8):
        body = term(rng, signature, "D", 3)
        guard = term(rng, signature, "F", 2)
        first = Term(op="Imp", args=(guard, Term(op="Gen", args=(body,))))
        second = Term(op="Gen", args=(Term(op="Imp", args=(guard, body)),))
        inner = Term(op="Asm", args=(Term(op="All", args=(guard,)),))
        outer = Term(op="Gen", args=(Term(op="Asm", args=(guard,)),))
        for start_term, end, expected in (
            (inner, outer, True),
            (inner, first, False),
            (first, second, None),
        ):
            answers = [
                bool(
                    invoke_entry(
                        module,
                        "proved",
                        (families.value(start_term, "D"), families.value(end, "D")),
                    ).value
                )
                for module, families in readers
            ]
            assert answers[0] == answers[1]
            assert expected is None or answers[0] is expected


NOTATION = """
notation Formulas for A
    all : "∀" x ". " B => All(x. B)
    atom : a " ~ " b => P(a, b)
    atom > all

notation Derivations for S
    gen : "Λ" x ". " B => Gen(x. B)
    asm : "⟨" F "⟩" => Asm(F)
    fresh : "↑" F => Open(Use(0), x h. Asm(F))
    fresh = gen

open notation Formulas
open notation Derivations

define quoted() : S.D !{} =
    return [| Λ x. ⟨∀ y. y ~ x⟩ |]

define spliced(f : S.F) : S.D !{} =
    return [| Λ x. ↑ $f |]

define printed(d : S.D) : String !{} =
    S.D.show(d)

define formula(f : A.F) : String !{} =
    S.F.show(f)
"""


def test_a_notation_of_an_extended_syntax_writes_terms_of_the_extension() -> None:
    """The template ``fresh`` binds an ``x`` and an ``h`` that no splice
    mentions: a formula moves past the first, and has no variable the
    second could be."""
    source = program(ONE + TWO + NOTATION)
    module, families = compiled(source, "S")
    quoted = run_named(module, "quoted", ()).value
    assert isinstance(quoted, RuntimeConstructor)
    atom = Term(op="P", args=(bound_var("T", 0), bound_var("T", 1)))
    formula = Term(op="All", args=(atom,))
    assumed = Term(op="Asm", args=(formula,))
    assert families.term(quoted, "D") == Term(op="Gen", args=(assumed,))
    shown = invoke_entry(module, "printed", (quoted,)).value
    assert shown == "Λx0. ⟨∀x1. x1 ~ x0⟩"
    open_formula = families.value(formula, "F")
    spliced = invoke_entry(module, "spliced", (open_formula,)).value
    assert isinstance(spliced, RuntimeConstructor)
    moved = Term(op="P", args=(bound_var("T", 0), bound_var("T", 2)))
    inside = Term(op="Asm", args=(Term(op="All", args=(moved,)),))
    use = Term(op="Use", args=(0,))
    assert families.term(spliced, "D") == Term(
        op="Gen", args=(Term(op="Open", args=(use, inside)),)
    )
    assert invoke_entry(module, "formula", (open_formula,)).value == "∀x0. x0 ~ #0"


def test_a_bare_inherited_sort_is_read_before_a_type_of_the_scope() -> None:
    """The root opens a module with a family ``Formula``, and ``Proofs``
    still takes the ``Formula`` it inherits; ``Other`` is that module's."""
    kinds = """\
export family Formula : Type
    constructor leaf : Formula

export family Other : Type
    constructor only : Other
"""
    root = PROOFS.replace(
        "import formulas as L\n", "import formulas as L\nimport kinds\nopen kinds\n"
    ).replace(
        "        Assumed : Formula -> Derivation\n",
        "        Assumed : Formula -> Derivation\n        Noted : Other -> Derivation\n",
    )
    signature = program(root, formulas=FORMULAS, kinds=kinds).syntaxes["Proofs"]
    assert signature.constructors["Assumed"].domain == ("Formula",)
    (other,) = signature.constructors["Noted"].domain
    assert signature.sorts[other].constant == "kinds:Other"


def test_a_judgment_over_inherited_sorts_is_the_extended_syntaxs() -> None:
    source = (
        ONE
        + TWO
        + """
judgment closed(t : T in)
    rule con : |- closed(C(n))
"""
    )
    program(source)


def test_an_extension_prints_what_it_declares() -> None:
    emitted = module_to_source(parse(ONE + TWO))
    assert "syntax S extends A\n" in emitted
    assert emitted.count("All :") == 1
    assert module_to_source(parse(emitted)) == emitted


def test_an_extended_syntax_of_a_nested_module() -> None:
    nested = (
        "module M\n"
        + "".join(
            f"    {line}\n" if line else "\n"
            for line in ONE.replace("syntax A", "export syntax A").splitlines()
        )
        + TWO.replace("extends A", "extends M.A")
        + "\ndefine same(f : M.A.F) : S.F !{} =\n    return f\n"
    )
    signature = program(nested).syntaxes["S"]
    assert "P" in {
        name.rpartition(".")[2].rpartition(":")[2] for name in signature.constructors
    }
    assert signature.sorts["F"].kind == "object"


def test_an_inherited_index_sort_may_be_bound() -> None:
    """``A`` names hypotheses and binds none, and ``S`` binds one over a
    formula that names it."""
    source = program(
        """\
syntax A
    sorts
        H : index
        F : object
    constructors
        Ref : H -> F

syntax S extends A
    sorts
        D : object
    constructors
        Bind : (h : H).F -> D

define moved(d : S.D) : S.D !{} =
    S.D.shift.H(d, 0, 2)
"""
    )
    module, families = compiled(source, "S")
    body = Term(op="Ref", args=(1,))
    value = families.value(Term(op="Bind", args=(body,)), "D")
    shifted = invoke_entry(module, "moved", (value,)).value
    assert isinstance(shifted, RuntimeConstructor)
    assert families.term(shifted, "D") == Term(
        op="Bind", args=(Term(op="Ref", args=(3,)),)
    )
