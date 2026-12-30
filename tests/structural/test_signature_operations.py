"""The generated QIEC term operations agree with the host operations.

A signature's sort families come with generated computations: shift,
substitution and instantiation, occurs, equality, order, hash, and
printing. Each is run on the reference machine over seeded random
well-scoped terms of a multi-sorted binding signature and compared with
`quivers.structural.binding` on the same terms.
"""

from __future__ import annotations

import random

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.parser import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.execution import run_named
from quivers.qiec.numbers import host_index
from quivers.transpile import UnsupportedConstruct, transpile
from quivers.structural.binding import (
    compare,
    free_variables,
    instantiate,
    show,
    weaken,
)
from quivers.program import Program
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.module import QiecModule
from quivers.structural.families import SignatureFamilies, signature_families
from quivers.structural.signature import (
    Signature,
    SortSubstitution,
    Substitution,
    Term,
    TermArg,
    bound_var,
    substitute,
)

SEED = 4791
SAMPLES = 60

SOURCE = """\
syntax Lambda
    sorts
        Term : object
        Type : object
        Name : data [vocab=["a", "b"]]
    constructors
        Base : Name -> Type
        Arr : Type, Type -> Type
        Forall : (a : Type).Type -> Type
        Const : Name -> Term
        Lam : (ty : Type), (x : Term : ty).Term -> Term
        App : Term, Term -> Term
        Let : Term, (x : Term).Term -> Term
        Split : Term, (x : Term, y : Term).Term -> Term
        TApp : Term, Type -> Term
"""


type _Compiled = tuple[Program, QiecModule, Signature, SignatureFamilies]
"""The program, its checked module, the signature, and its families."""


@pytest.fixture(scope="module")
def compiled() -> _Compiled:
    """The compiled signature, its module, and its families.

    Returns
    -------
    _Compiled
        The program, the checked module, the signature, and the families.
    """
    program = loads(SOURCE)
    module = program.qiec
    assert module is not None
    signature = program.syntaxes["Lambda"]
    return program, module, signature, signature_families(signature, module.module)


def _random_term(
    rng: random.Random,
    signature: Signature,
    context: tuple[str, ...],
    sort: str,
    size: int,
) -> Term:
    """A random well-scoped term of a sort, read off the signature.

    Parameters
    ----------
    rng : random.Random
        The generator.
    signature : Signature
        The signature.
    context : tuple of str
        The sorts of the free variables, outermost first.
    sort : str
        The sort.
    size : int
        A depth bound.

    Returns
    -------
    Term
        The term.
    """
    variables = context.count(sort)
    if variables and (size <= 0 or rng.random() < 0.3):
        return bound_var(sort, rng.randrange(variables))
    options = [c for c in signature.constructors_t if c.codomain == sort]
    if size <= 0:
        options = [
            c
            for c in options
            if all(signature.sorts[d].kind != "object" for d in c.domain)
        ]
    chosen = rng.choice(options)
    arguments: list[TermArg] = []
    for position, argument_sort in enumerate(chosen.domain):
        if signature.sorts[argument_sort].kind == "data":
            arguments.append(rng.choice(("a", "b")))
            continue
        inner = context + tuple(v.sort for v in chosen.bound_at(position))
        arguments.append(_random_term(rng, signature, inner, argument_sort, size - 1))
    return Term(op=chosen.name, args=tuple(arguments))


def _cases(signature: Signature) -> list[tuple[tuple[str, ...], str, Term]]:
    """Seeded random terms with contexts and sorts.

    Parameters
    ----------
    signature : Signature
        The signature.

    Returns
    -------
    list of tuple
        ``(context, sort, term)``.
    """
    rng = random.Random(SEED)
    found = []
    for _ in range(SAMPLES):
        context = tuple(
            rng.choice(("Term", "Type")) for _ in range(rng.randrange(0, 3))
        )
        sort = rng.choice(("Term", "Type"))
        found.append((context, sort, _random_term(rng, signature, context, sort, 4)))
    return found


def test_operations_are_generated_per_sort(compiled: _Compiled) -> None:
    """Pin the generated names."""
    _, module, _, _ = compiled
    names = {computation.name for computation in module.computations}
    for sort in ("Term", "Type"):
        for operation in (
            "shift.Term",
            "shift.Type",
            "subst.Term",
            "subst.Type",
            "instantiate.Term",
            "instantiate.Type",
            "occurs.Term",
            "occurs.Type",
            "eq",
            "ord",
            "hash",
            "show",
        ):
            assert f"Lambda.{sort}.{operation}" in names


def test_shift_and_substitution_agree_with_the_host(compiled: _Compiled) -> None:
    """Differential: generated shift and instantiate equal the host's."""
    _, module, signature, families = compiled
    rng = random.Random(SEED + 1)
    for context, sort, term in _cases(signature):
        value = families.value(term, sort)
        amounts = {kind: rng.randrange(0, 4) for kind in ("Term", "Type")}
        shifted = value
        for kind, amount in amounts.items():
            shifted = run_named(
                module, f"Lambda.{sort}.shift.{kind}", (shifted, 0, amount)
            ).value
            assert isinstance(shifted, RuntimeConstructor)
        new = tuple(kind for kind, amount in amounts.items() for _ in range(amount))
        assert families.term(shifted, sort) == weaken(term, new, signature)
        bound_sort = rng.choice(("Term", "Type"))
        body = _random_term(rng, signature, (*context, bound_sort), sort, 3)
        replacement = _random_term(rng, signature, context, bound_sort, 2)
        result = run_named(
            module,
            f"Lambda.{sort}.instantiate.{bound_sort}",
            (
                families.value(body, sort),
                families.value(replacement, bound_sort),
            ),
        ).value
        assert isinstance(result, RuntimeConstructor)
        assert families.term(result, sort) == instantiate(
            body, (replacement,), signature
        )
        if len(context) >= 2 and context[-2] == bound_sort:
            # The value is a term of the context without the variable it
            # replaces, which is the second of its sort when the innermost
            # one shares the sort and the first otherwise.
            remaining = (*context[:-2], context[-1])
            value = _random_term(rng, signature, remaining, bound_sort, 2)
            general = run_named(
                module,
                f"Lambda.{sort}.subst.{bound_sort}",
                (
                    families.value(term, sort),
                    context[-1:].count(bound_sort),
                    families.value(value, bound_sort),
                ),
            ).value
            assert isinstance(general, RuntimeConstructor)
            kept = context[-1:].count(bound_sort)
            sigma = Substitution.of(
                (
                    SortSubstitution(
                        sort=bound_sort,
                        replacements=(
                            *(bound_var(bound_sort, i) for i in range(kept)),
                            value,
                        ),
                        shift=kept,
                    ),
                )
            )
            assert families.term(general, sort) == substitute(term, sigma, signature)


def test_occurs_eq_ord_hash_and_show_agree(compiled: _Compiled) -> None:
    """Differential: the observers agree with the host operations."""
    _, module, signature, families = compiled
    cases = _cases(signature)
    for context, sort, term in cases:
        value = families.value(term, sort)
        free = free_variables(term, signature)
        for kind in ("Term", "Type"):
            for index in range(context.count(kind) + 1):
                occurs = run_named(
                    module, f"Lambda.{sort}.occurs.{kind}", (value, index)
                ).value
                assert bool(occurs) is ((kind, index) in free)
        printed = run_named(module, f"Lambda.{sort}.show", (value,)).value
        assert printed == show(term, signature, naming="level")
    hashes: dict[Term, int] = {}
    for (_, sort, left), (_, other, right) in zip(cases, cases[1:] + cases[:1]):
        if sort != other:
            continue
        one, two = families.value(left, sort), families.value(right, sort)
        equal = run_named(module, f"Lambda.{sort}.eq", (one, two)).value
        assert bool(equal) is (left == right)
        order = run_named(module, f"Lambda.{sort}.ord", (one, two)).value
        assert host_index(order, "order") == compare(left, right)
        digest = host_index(
            run_named(module, f"Lambda.{sort}.hash", (one,)).value, "hash"
        )
        assert hashes.setdefault(left, digest) == digest
    assert len(set(hashes.values())) == len(hashes)
    for context, sort, term in cases[:10]:
        value = families.value(term, sort)
        assert bool(run_named(module, f"Lambda.{sort}.eq", (value, value)).value)
        assert (
            host_index(
                run_named(module, f"Lambda.{sort}.ord", (value, value)).value,
                "order",
            )
            == 0
        )


@pytest.mark.parametrize("sort", ["Term", "Type"])
def test_observers_separate_open_terms_by_their_free_variables(
    compiled: _Compiled, sort: str
) -> None:
    """Compare the observers on every pair of variables and of terms over them."""
    _, module, signature, families = compiled
    variables = [bound_var(sort, index) for index in range(4)]
    if sort == "Term":
        # The second field is under a binder, so each index is one higher there.
        terms = variables + [
            Term(op="Let", args=(one, two)) for one in variables for two in variables
        ]
    else:
        terms = variables + [
            Term(op="Arr", args=(one, two)) for one in variables for two in variables
        ]
    assert sum(bool(free_variables(term, signature)) for term in terms) == len(terms)
    values = [families.value(term, sort) for term in terms]
    hashes: set[int] = set()
    printed: set[str] = set()
    for place, one in enumerate(values):
        for other, two in enumerate(values):
            equal = run_named(module, f"Lambda.{sort}.eq", (one, two)).value
            assert bool(equal) is (place == other)
            order = run_named(module, f"Lambda.{sort}.ord", (one, two)).value
            # `terms` lists variables first, then pairs from left to right.
            assert host_index(order, "order") == (place > other) - (place < other)
        digest = run_named(module, f"Lambda.{sort}.hash", (one,)).value
        hashes.add(host_index(digest, "hash"))
        shown = run_named(module, f"Lambda.{sort}.show", (one,)).value
        assert isinstance(shown, str)
        printed.add(shown)
    assert len(hashes) == len(printed) == len(terms)


def test_program_run_converts_structural_terms(compiled: _Compiled) -> None:
    """Require Program.run to take and return structural terms."""
    program, _, signature, _ = compiled
    term = Term(op="Let", args=(Term(op="Const", args=("a",)), bound_var("Term", 0)))
    result = program.run("Lambda.Term.shift.Term", term, 0, 2)
    assert result.value == term
    body = Term(op="App", args=(bound_var("Term", 0), bound_var("Term", 0)))
    replaced = program.run(
        "Lambda.Term.instantiate.Term", body, Term(op="Const", args=("b",))
    )
    assert replaced.value == instantiate(
        body, (Term(op="Const", args=("b",)),), signature
    )


TRANSPILED = """\
syntax Lambda
    sorts
        Term : object
        Name : data [vocab=["a", "b"]]
    constructors
        Const : Name -> Term
        App : Term, Term -> Term
        Let : Term, (x : Term).Term -> Term

define stable(t : Lambda.Term) : Int !{} =
    let shifted <- Lambda.Term.shift.Term(t, 0, 1)
    let same <- Lambda.Term.eq(t, shifted)
    if same then
        return 1
    else
        return 0

export stable
"""

RENDERED = ("church", "edward2", "gen", "numpyro", "pymc", "pyro", "turing", "webppl")
"""Targets whose capability sets cover case analysis, recursion, and arithmetic."""

REFUSED = {
    "bugs": "requires the `arithmetic` QIEC capability",
    "jags": "requires the `arithmetic` QIEC capability",
    "stan": "requires the `case` QIEC capability",
}
"""Targets that refuse, with the capability they lack."""


@pytest.mark.parametrize("target", RENDERED)
def test_generated_operations_transpile_where_computations_do(target: str) -> None:
    """Require each capable target to render the generated operations."""
    rendered = str(transpile(parse(TRANSPILED), target=target))
    assert "Lambda__Term__shift__Term" in rendered and "Lambda__Term__eq" in rendered


@pytest.mark.parametrize("target", sorted(REFUSED))
def test_other_targets_refuse_by_capability(target: str) -> None:
    """Require a target without the capability to refuse, naming it."""
    with pytest.raises(UnsupportedConstruct, match=REFUSED[target]):
        transpile(parse(TRANSPILED), target=target)


def test_generated_operations_run_from_source(compiled: _Compiled) -> None:
    """Require a computation calling the generated operations to run."""
    program = loads(TRANSPILED)
    closed = Term(
        op="App", args=(Term(op="Const", args=("a",)), Term(op="Const", args=("b",)))
    )
    opened = Term(op="Let", args=(closed, bound_var("Term", 1)))
    stable = program.run("stable", closed).value
    unstable = program.run("stable", opened).value
    assert isinstance(stable, torch.Tensor) and isinstance(unstable, torch.Tensor)
    assert int(stable) == 1
    assert int(unstable) == 0


def _app(left: Term, right: Term) -> Term:
    return Term(op="App", args=(left, right))


@pytest.mark.parametrize(
    ("term", "index", "value", "expected"),
    [
        (bound_var("Term", 2), 2, bound_var("Term", 0), bound_var("Term", 0)),
        (
            _app(bound_var("Term", 2), bound_var("Term", 1)),
            2,
            bound_var("Term", 0),
            _app(bound_var("Term", 0), bound_var("Term", 1)),
        ),
        (bound_var("Term", 0), 0, bound_var("Term", 5), bound_var("Term", 5)),
        (
            bound_var("Term", 2),
            2,
            Term(op="Const", args=("a",)),
            Term(op="Const", args=("a",)),
        ),
        # Under the binder of Let, the value is weakened by one and the
        # index it replaces is one higher.
        (
            Term(
                op="Let",
                args=(
                    bound_var("Term", 1),
                    _app(bound_var("Term", 2), bound_var("Term", 3)),
                ),
            ),
            1,
            bound_var("Term", 0),
            Term(
                op="Let",
                args=(
                    bound_var("Term", 0),
                    _app(bound_var("Term", 1), bound_var("Term", 2)),
                ),
            ),
        ),
    ],
)
def test_substitution_puts_the_value_in_unchanged_at_the_top(
    compiled: _Compiled,
    term: Term,
    index: int,
    value: Term,
    expected: Term,
) -> None:
    """``t[u/j]`` weakens ``u`` only past the binders it crosses, whatever
    ``j`` is: the value is a term of the context without variable ``j``."""
    _, module, _, families = compiled
    result = run_named(
        module,
        "Lambda.Term.subst.Term",
        (
            families.value(term, "Term"),
            index,
            families.value(value, "Term"),
        ),
    ).value
    assert isinstance(result, RuntimeConstructor)
    assert families.term(result, "Term") == expected


NAMES_SORT = """\
syntax Logic
    sorts
        Term : object
        Names : object
        Name : data
    constructors
        Fun : Name -> Term
        Bind : (x : Term).Names -> Names
"""


def test_a_sort_taking_the_name_list_family_is_refused() -> None:
    """``Logic.Names`` is the family ``show`` threads display names through
    when every data sort holds strings or integers; a sort of that name is
    refused with the clash, and the same syntax loads with the sort renamed."""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(NAMES_SORT)
    assert raised.value.message == (
        "syntax 'Logic' declares a sort 'Names', whose family 'Logic.Names' is "
        "the family of the display names `show` gives bound variables, generated "
        "because every data sort holds strings or integers; rename the sort"
    )
    loads(NAMES_SORT.replace("Names", "Vars"))
