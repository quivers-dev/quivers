"""The variables of each sort of a syntax are numbered on their own.

``Σ.S.var(i)`` is the ``i``-th enclosing binder of sort ``S``, and an
argument of an index sort counts the binders of that sort. Programs, the
generated operations, quotations and every deduction engine read a term
this way. The oracle is the host's calculus, which numbers them the same
way and is checked against named substitution on its own.
"""

from __future__ import annotations

import random

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.compiler._deduction_terms import atom_term
from quivers.dsl.compiler._prelude import CompileError
from quivers.program import Program
from quivers.qiec._ground_binding import Ground
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.entries import invoke_entry
from quivers.qiec.execution import run_named
from quivers.qiec.module import QiecModule
from quivers.qiec.numbers import host_index
from quivers.stochastic.agenda import DeductionSystem
from quivers.structural.binding import instantiate, weaken
from quivers.structural.families import (
    SignatureFamilies,
    SignatureFamilyError,
    signature_families,
)
from quivers.structural.signature import Signature, Term, TermArg, bound_var

SEED = 20260118
SAMPLES = 80

SYNTAX = """import std.semiring

object Domain : FinSet 1

syntax FO
    sorts
        Term : object
        Proof : object
        Hyp : index
    constructors
        Con : Term
        Fun : Term, Term -> Term
        Use : Hyp -> Proof
        At : Proof, Term -> Proof
        Gen : (x : Term).Proof -> Proof
        Imp : Term, (h : Hyp).Proof -> Proof
        Let : Proof, (p : Proof).Proof -> Proof
        Unpack : Proof, (x : Term, h : Hyp).Proof -> Proof
"""

HOLDS = """
define holds(rows : G.WeightedItems, wanted : G.Item) : Bool !{} =
    case rows
        G.weighted_nil =>
            return false
        G.weighted_cons(item, weight, tail) =>
            let same = item == wanted
            if same then
                return weight
            else
                holds(tail, wanted)
"""

STEPS = (
    SYNTAX
    + """
deduction G[W = std.semiring.Boolean] : Domain -> Domain
    constructor red : FO.Proof -> Item
    constructor got : FO.Proof -> Item
    rule beta : red(At(Gen(x. M[x]), T)) |- got(M[T])
    rule cut : red(Let(Q, p. M[p])) |- got(M[Q])
    rule inner : red(Imp(A, h. At(Gen(x. M[x]), T))) |- got(Imp(A, h. M[T]))
    rule swap : red(Gen(x. Gen(y. Let(Q[x], p. M[x, y, p])))) |- got(Gen(y. Gen(x. Let(Q[x], p. M[x, y, p]))))

"""
    + HOLDS
    + """
define closed(p : FO.Proof, q : FO.Proof) : Bool !{} =
    let rows <- G.closure(G.weighted_cons(G.red(p), true, G.weighted_nil))
    holds(rows, G.got(q))

define searched(p : FO.Proof, q : FO.Proof) : Bool !{} =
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
)


@pytest.fixture(scope="module")
def steps() -> tuple[Program, QiecModule, Signature, SignatureFamilies]:
    """The deduction of reduction steps, compiled.

    Returns
    -------
    tuple
        The program, its module, the syntax's signature and its families.
    """
    program = loads(STEPS)
    module = program.qiec
    assert module is not None
    signature = program.syntaxes["FO"]
    return program, module, signature, signature_families(signature, module.module)


def _term(
    rng: random.Random,
    signature: Signature,
    context: tuple[str, ...],
    sort: str,
    size: int,
) -> Term:
    """A random host term of a sort in a context.

    Parameters
    ----------
    rng : random.Random
        The generator.
    signature : Signature
        The signature.
    context : tuple of str
        The sorts of the free variables, outermost first; it holds one of
        each sort, so that every sort has a leaf.
    sort : str
        The sort.
    size : int
        The remaining nesting.

    Returns
    -------
    Term
        The term.
    """

    def named(wanted: str) -> int:
        return rng.randrange(context.count(wanted))

    if size <= 0 or rng.random() < 0.25:
        if sort == "Proof" and rng.random() < 0.5:
            return Term(op="Use", args=(named("Hyp"),))
        return bound_var(sort, named(sort))
    chosen = rng.choice([c for c in signature.constructors_t if c.codomain == sort])
    arguments: list[TermArg] = []
    for position, argument in enumerate(chosen.domain):
        inner = (*context, *(v.sort for v in chosen.bound_at(position)))
        if argument == "Hyp":
            arguments.append(named("Hyp"))
        else:
            arguments.append(_term(rng, signature, inner, argument, size - 1))
    return Term(op=chosen.name, args=tuple(arguments))


CONTEXT = ("Hyp", "Term", "Proof", "Term", "Hyp")


def test_a_term_and_a_hypothesis_are_numbered_apart(steps):
    """The binders around a variable that are of another sort do not count:
    in ``∀x. (A ⇒ h. h x)`` and ``A ⇒ h. ∀x. h x`` both are number zero."""
    _, _, _, families = steps
    used = Term(op="At", args=(Term(op="Use", args=(0,)), bound_var("Term", 0)))
    con = Term(op="Con", args=())
    host = Term(op="Imp", args=(con, Term(op="Gen", args=(used,))))
    value = families.value(host, "Proof")
    assert _ground(value, families) == (
        "Imp",
        "Con",
        ("Gen", ("At", ("Use", 0), ("FO.Term.var", 0))),
    )
    assert families.term(value) == host
    other = Term(op="Gen", args=(Term(op="Imp", args=(con, used)),))
    assert _ground(families.value(other, "Proof"), families) == (
        "Gen",
        ("Imp", "Con", ("At", ("Use", 0), ("FO.Term.var", 0))),
    )


def _ground(value: RuntimeConstructor, families: SignatureFamilies) -> Ground:
    """A family value as nested tuples of its constructors' names.

    Parameters
    ----------
    value : RuntimeConstructor
        The value.
    families : SignatureFamilies
        The families of its syntax.

    Returns
    -------
    Ground
        The tree.
    """
    (name,) = [
        name
        for name, declared in families.constructors.items()
        if declared.id == value.constructor
    ]
    fields = tuple(
        _ground(field, families)
        if isinstance(field, RuntimeConstructor)
        else host_index(field, "index")
        for field in value.fields
    )
    return (name, *fields) if fields else name


def test_the_conversion_inverts_on_open_terms(steps):
    _, _, signature, families = steps
    rng = random.Random(SEED)
    for _ in range(SAMPLES):
        sort = rng.choice(("Term", "Proof"))
        term = _term(rng, signature, CONTEXT, sort, 4)
        assert families.term(families.value(term, sort), sort) == term


def test_a_variable_stands_only_at_its_own_sort(steps):
    _, _, _, families = steps
    with pytest.raises(SignatureFamilyError, match="stands where sort 'Proof'"):
        families.value(bound_var("Term", 0), "Proof")


def _agree(
    module: QiecModule,
    start: RuntimeConstructor,
    end: RuntimeConstructor,
    expected: bool,
) -> None:
    """Require the chart and the certificate search to decide a step alike.

    Parameters
    ----------
    module : QiecModule
        The module.
    start, end : RuntimeConstructor
        The proofs.
    expected : bool
        Whether the step holds.
    """
    for engine in ("closed", "searched"):
        assert bool(invoke_entry(module, engine, (start, end)).value) is expected, (
            engine
        )


def test_every_engine_contracts_as_the_host_calculus_does(steps):
    """``beta``, ``cut`` and ``inner`` instantiate a body with parameters of
    one sort under binders of others, and agree with the host."""
    _, module, signature, families = steps
    rng = random.Random(SEED + 1)
    for _ in range(12):
        for sort, build in (
            ("Term", lambda b, v: ("At", (Term(op="Gen", args=(b,)), v))),
            ("Proof", lambda b, v: ("Let", (v, b))),
        ):
            body = _term(rng, signature, (*CONTEXT, sort), "Proof", 3)
            value = _term(rng, signature, CONTEXT, sort, 2)
            op, args = build(body, value)
            start = families.value(Term(op=op, args=args), "Proof")
            end = instantiate(body, (value,), signature)
            _agree(module, start, families.value(end, "Proof"), True)
            wrong = Term(op="Let", args=(end, bound_var("Proof", 0)))
            _agree(module, start, families.value(wrong, "Proof"), False)
        body = _term(rng, signature, (*CONTEXT, "Term"), "Proof", 3)
        value = _term(rng, signature, CONTEXT, "Term", 2)
        head = _term(rng, signature, CONTEXT, "Term", 1)
        end = instantiate(body, (value,), signature)
        # Under the hypothesis, the body and the value do not mention it.
        lifted = weaken(Term(op="Gen", args=(body,)), ("Hyp",), signature)
        redex = Term(op="At", args=(lifted, weaken(value, ("Hyp",), signature)))
        start = Term(op="Imp", args=(head, redex))
        contracted = Term(op="Imp", args=(head, weaken(end, ("Hyp",), signature)))
        _agree(
            module,
            families.value(start, "Proof"),
            families.value(contracted, "Proof"),
            True,
        )


def test_a_body_that_uses_the_hypothesis_is_no_instance_of_one_that_does_not(steps):
    """``inner`` writes ``M[x]`` under ``h`` without ``h``, so a body that
    names it does not match, though a free hypothesis with the same number
    outside does."""
    _, module, _, families = steps
    con = Term(op="Con", args=())
    for used, expected in ((1, True), (0, False)):
        body = Term(op="At", args=(Term(op="Use", args=(used,)), bound_var("Term", 0)))
        redex = Term(op="At", args=(Term(op="Gen", args=(body,)), con))
        end = Term(op="At", args=(Term(op="Use", args=(used,)), con))
        _agree(
            module,
            families.value(Term(op="Imp", args=(con, redex)), "Proof"),
            families.value(Term(op="Imp", args=(con, end)), "Proof"),
            expected,
        )


SWAPPED = """
define prove() : Bool !{} =
    let body = At(At(Use(2), FO.Term.var(0)), FO.Term.var(1))
    let turned = At(At(Use(2), FO.Term.var(1)), FO.Term.var(0))
    let start = Gen(Gen(Let(At(FO.Proof.var(0), FO.Term.var(1)), At(FO.Proof.var(0), FO.Term.var(0)))))
    let end = Gen(Gen(Let(At(FO.Proof.var(0), FO.Term.var(0)), At(FO.Proof.var(0), FO.Term.var(1)))))
    let one <- closed(start, end)
    let two <- searched(start, end)
    let three <- closed(start, start)
    return one && two && not three
"""


def test_exchanging_two_binders_of_one_sort_keeps_the_others():
    """``swap`` exchanges the term binders; the free proof variable and the
    one the ``Let`` binds keep their numbers."""
    program = loads(STEPS + SWAPPED)
    assert bool(program.run("prove").value)


def test_the_agenda_engine_agrees():
    system = loads(STEPS).deductions["G"]
    assert isinstance(system, DeductionSystem)

    def label(sort: str, name: str) -> str:
        return f"FO.{sort}::{name}"

    con = atom_term(label("Term", "Con"))
    var = (label("Term", "FO.Term.var"), 0)
    body = (
        label("Proof", "Imp"),
        con,
        (label("Proof", "At"), (label("Proof", "Use"), 0), var),
    )
    redex = (label("Proof", "At"), (label("Proof", "Gen"), body), con)
    result = system.run([], extra_axioms=[(("red", redex), torch.tensor(1.0))])
    derived = {item for item, weight in result.chart.items() if float(weight) > 0}
    contracted = (
        label("Proof", "Imp"),
        con,
        (label("Proof", "At"), (label("Proof", "Use"), 0), con),
    )
    assert ("got", contracted) in derived
    assert len([item for item in derived if item[0] == "got"]) == 1


BOUNDS = (
    SYNTAX
    + """
deduction G[W = std.semiring.Boolean] : Domain -> Domain
    constructor world : Nat, Nat, Nat -> Item
    constructor candidate : FO.Proof -> Item
    constructor closed : FO.Proof -> Item
    constructor given : FO.Term -> Item
    constructor named : FO.Term -> Item
    rule in_scope[P : FO.Proof[N, K, H]] : world(N, K, H), candidate(P) |- closed(P)
    rule in_terms[T : FO.Term[N]] : world(N, K, H), given(T) |- named(T)
"""
)

SCOPED = (
    BOUNDS
    + HOLDS
    + """
define facts(n : Int, k : Int, h : Int, p : FO.Proof) : G.WeightedItems !{} =
    return G.weighted_cons(G.world(n, k, h), true, G.weighted_cons(G.candidate(p), true, G.weighted_nil))

define closed(n : Int, k : Int, h : Int, p : FO.Proof) : Bool !{} =
    let start <- facts(n, k, h, p)
    let rows <- G.closure(start)
    holds(rows, G.closed(p))

define searched(n : Int, k : Int, h : Int, p : FO.Proof) : Bool !{} =
    let start <- facts(n, k, h, p)
    let result <- G.Certificate.search(start, G.closed(p), 100, 10000, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false
"""
)


def test_each_bound_counts_the_variables_of_its_sort():
    """A proof holds variables of three sorts, so its scope is three bounds
    in the order of the ``sorts`` block, and each admits exactly the numbers
    below it."""
    program = loads(SCOPED)
    signature = program.syntaxes["FO"]
    module = program.qiec
    assert module is not None
    families = signature_families(signature, module.module)
    # The free variables: Term 1, Proof 0 and Hyp 2, the first two under a
    # binder of their sort.
    used = Term(op="At", args=(Term(op="Use", args=(2,)), bound_var("Term", 2)))
    both = Term(op="Gen", args=(Term(op="Let", args=(used, bound_var("Proof", 1))),))
    value = families.value(both, "Proof")
    assert _ground(value, families) == (
        "Gen",
        ("Let", ("At", ("Use", 2), ("FO.Term.var", 2)), ("FO.Proof.var", 1)),
    )
    for bounds, expected in (
        ((2, 1, 3), True),
        ((1, 1, 3), False),
        ((2, 0, 3), False),
        ((2, 1, 2), False),
        ((3, 2, 1), False),
    ):
        for engine in ("closed", "searched"):
            found = invoke_entry(module, engine, (*bounds, value)).value
            assert bool(found) is expected, (engine, bounds)


@pytest.mark.parametrize(
    ("written", "bounds"), [("N", "1 bound,"), ("N, K", "2 bounds,")]
)
def test_a_scope_with_the_wrong_number_of_bounds_is_refused(written: str, bounds: str):
    source = BOUNDS.replace("N, K, H]]", f"{written}]]")
    with pytest.raises(CompileError) as raised:
        loads(source)
    message = str(raised.value)
    assert f"declares `P : FO.Proof[{written}]`, with {bounds}" in message
    assert "variables of 3 sorts; write one bound for each, in this order: " in message
    assert message.endswith("FO.Term, FO.Proof, FO.Hyp")


def test_a_scoped_term_takes_the_bound_of_the_sort_it_can_hold():
    """A term holds no proof, so one bound is right for it and two are not."""
    source = BOUNDS
    loads(source)
    with pytest.raises(CompileError, match="can hold variables of 1 sort;"):
        loads(source.replace("FO.Term[N]", "FO.Term[N, K]"))


NOTATION = (
    SYNTAX
    + """
notation Paper for FO
    gen : "∀" x ". " M => Gen(x. M)
    use : "⟨" M "⟩ " N => At(M, N)
    twice : "twice " M => Gen(y. Let(M, q. M))

open notation Paper

define quoted() : FO.Proof !{} =
    return [| ∀ x. Imp(Con, h. ⟨Use(h)⟩ x) |]

define spliced(t : FO.Proof) : FO.Proof !{} =
    return [| twice $t |]
"""
)


def test_a_quotation_numbers_each_name_among_its_sort():
    program = loads(NOTATION)
    module = program.qiec
    assert module is not None
    families = signature_families(program.syntaxes["FO"], module.module)
    quoted = run_named(module, "quoted", ()).value
    assert isinstance(quoted, RuntimeConstructor)
    assert _ground(quoted, families) == (
        "Gen",
        ("Imp", "Con", ("At", ("Use", 0), ("FO.Term.var", 0))),
    )
    host = Term(op="At", args=(bound_var("Proof", 0), bound_var("Term", 0)))
    value = families.value(host, "Proof")
    spliced = run_named(module, "spliced", (value,)).value
    assert isinstance(spliced, RuntimeConstructor)
    # The production's two binders are of different sorts: the first copy of
    # the splice passes the term's, the second both, each by one.
    assert _ground(spliced, families) == (
        "Gen",
        (
            "Let",
            ("At", ("FO.Proof.var", 0), ("FO.Term.var", 1)),
            ("At", ("FO.Proof.var", 1), ("FO.Term.var", 1)),
        ),
    )
    shown = run_named(module, "FO.Proof.show", (spliced,)).value
    assert shown == "twice (⟨Proof#0⟩ Term#0)"
    printed = run_named(module, "FO.Proof.show", (quoted,)).value
    assert printed == "∀x0. Imp(Con, x1. ⟨Use(x1)⟩ x0)"


CASES = (
    SYNTAX
    + """
define opened(p : FO.Proof) : FO.Proof !{} =
    case p
        Unpack(q, x h. body) =>
            return At(Use(h), x)
        Gen(x. Gen(y. body)) =>
            return At(FO.Proof.var(0), x)
        Imp(a, h. body) =>
            return Use(h)
        other =>
            return other
"""
)


def test_a_case_names_each_binder_among_its_sort():
    """A name a pattern gives a binder is the variable's number among its
    own sort in the scope of the body it is written before: a term variable,
    or the plain index of a hypothesis."""
    program = loads(CASES)
    module = program.qiec
    assert module is not None
    families = signature_families(program.syntaxes["FO"], module.module)
    leaf = Term(op="Use", args=(0,))
    con = Term(op="Con", args=())
    for term, expected in (
        (
            Term(op="Unpack", args=(leaf, leaf)),
            ("At", ("Use", 0), ("FO.Term.var", 0)),
        ),
        (
            Term(op="Gen", args=(Term(op="Gen", args=(leaf,)),)),
            ("At", ("FO.Proof.var", 0), ("FO.Term.var", 0)),
        ),
        (Term(op="Imp", args=(con, leaf)), ("Use", 0)),
        (leaf, ("Use", 0)),
    ):
        value = families.value(term, "Proof")
        opened = run_named(module, "opened", (value,)).value
        assert isinstance(opened, RuntimeConstructor)
        assert _ground(opened, families) == expected


def test_an_index_sort_no_constructor_binds_has_variables() -> None:
    """``Ref`` names a hypothesis that only a context provides: it is
    renumbered, found and printed like a bound one."""
    source = loads(
        """\
syntax A
    sorts
        H : index
        F : object
    constructors
        Ref : H -> F
        And : F, F -> F
"""
    )
    module = source.qiec
    assert module is not None
    families = signature_families(source.syntaxes["A"], module.module)
    value = families.value(
        Term(op="And", args=(Term(op="Ref", args=(0,)), Term(op="Ref", args=(2,)))), "F"
    )
    moved = invoke_entry(module, "A.F.shift.H", (value, 1, 4)).value
    assert isinstance(moved, RuntimeConstructor)
    assert families.term(moved, "F") == Term(
        op="And", args=(Term(op="Ref", args=(0,)), Term(op="Ref", args=(6,)))
    )
    assert bool(invoke_entry(module, "A.F.occurs.H", (value, 2)).value)
    assert not invoke_entry(module, "A.F.occurs.H", (value, 1)).value
    assert invoke_entry(module, "A.F.show", (value,)).value == "And(Ref(#0), Ref(#2))"


@pytest.mark.parametrize(
    ("operation", "arguments", "result"),
    [("shift", "t, 0, 1", "A.F"), ("occurs", "t, 0", "Bool")],
)
def test_a_missing_variable_sort_names_the_available_operation(
    operation: str, arguments: str, result: str
) -> None:
    source = f"""
syntax A
    sorts
        H : index
        F : object
    constructors
        Ref : H -> F

define missing(t : A.F) : {result} !{{}} =
    A.F.{operation}({arguments})
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    message = str(raised.value)
    assert f"A.F.{operation}.H" in message
    assert "deriving" not in message
