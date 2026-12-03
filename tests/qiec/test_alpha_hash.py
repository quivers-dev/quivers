"""Subterm hashing modulo alpha-equivalence, checked against de Bruijn terms.

The reference decides alpha-equivalence the slow, obvious way: convert both
terms to de Bruijn form (bound locals as indices, free locals by name) and
compare. The e-summary hash must agree with it on every pair of a seeded
random sample that includes shadowing, free locals, and capture-avoiding
renamings, so both its false positives and its false negatives are pinned.
"""

from __future__ import annotations

import random

import pytest

from quivers.qiec.entries import EntryParameter
from quivers.qiec.content_hash import (
    ContentHashError,
    HashConsTable,
    alpha_hash,
    alpha_hashes,
)
from quivers.qiec.terms import (
    Bind,
    Computation,
    LetBinding,
    LetValue,
    LiteralValue,
    Local,
    Return,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import INT, REAL

NAMES = ("a", "b", "c")
"""Few names, so random terms shadow and capture often."""

TERMS = 160
"""How many random computations are compared pairwise."""

type Reference = tuple[str | int | float | Reference, ...]


def local(name: str) -> Local:
    return Local(name=name, type=REAL)


def value(rng: random.Random, scope: list[str], depth: int) -> Value:
    """A random value over locals in scope (and some free ones)."""
    choice = rng.random()
    if depth <= 0 or choice < 0.35:
        if scope and rng.random() < 0.7:
            return Var(local=local(rng.choice(scope)))
        if rng.random() < 0.3:
            return Var(local=local(rng.choice(NAMES)))
        return LiteralValue(value=float(rng.randint(0, 2)), type=REAL)
    if choice < 0.7:
        items = tuple(value(rng, scope, depth - 1) for _ in range(rng.randint(1, 3)))
        return TupleValue(items=items, result_type=REAL)
    bindings: list[LetBinding] = []
    inner = list(scope)
    for _ in range(rng.randint(1, 2)):
        bound = value(rng, inner, depth - 1)
        name = rng.choice(NAMES)
        bindings.append(LetBinding(binder=local(name), value=bound))
        inner.append(name)
    return LetValue(
        bindings=tuple(bindings), body=value(rng, inner, depth - 1), result_type=REAL
    )


def computation(rng: random.Random, scope: list[str], depth: int) -> Computation:
    """A random computation of binds and returns."""
    if depth <= 0 or rng.random() < 0.3:
        return Return(value=value(rng, scope, depth))
    name = rng.choice(NAMES)
    return Bind(
        binder=local(name),
        first=computation(rng, scope, depth - 1),
        then=computation(rng, [*scope, name], depth - 1),
    )


def reference(term: Value | Computation, scope: tuple[str, ...] = ()) -> Reference:
    """The de Bruijn form: bound locals by index, free locals by name."""
    if isinstance(term, Var):
        name = term.local.name
        for index, bound in enumerate(reversed(scope)):
            if bound == name:
                return ("bound", index)
        return ("free", name)
    if isinstance(term, LiteralValue):
        assert isinstance(term.value, float)
        return ("literal", term.value)
    if isinstance(term, TupleValue):
        return ("tuple", *(reference(item, scope) for item in term.items))
    if isinstance(term, LetValue):
        parts: list[Reference] = []
        inner = scope
        for binding in term.bindings:
            parts.append(reference(binding.value, inner))
            inner = (*inner, binding.binder.name)
        return ("let", tuple(parts), reference(term.body, inner))
    if isinstance(term, Return):
        return ("return", reference(term.value, scope))
    if isinstance(term, Bind):
        return (
            "bind",
            reference(term.first, scope),
            reference(term.then, (*scope, term.binder.name)),
        )
    raise TypeError(type(term))


def renamed[T: (Value, Computation)](term: T, rng: random.Random) -> T:
    """A capture-avoiding renaming of every binder to a fresh name."""
    counter = iter(range(10_000))

    def go(item: Value | Computation, env: dict[str, str]) -> Value | Computation:
        if isinstance(item, Var):
            return Var(local=local(env.get(item.local.name, item.local.name)))
        if isinstance(item, LiteralValue):
            return item
        if isinstance(item, TupleValue):
            return TupleValue(
                items=tuple(go(part, env) for part in item.items),  # type: ignore[misc]
                result_type=REAL,
            )
        if isinstance(item, LetValue):
            bindings: list[LetBinding] = []
            inner = dict(env)
            for binding in item.bindings:
                bound = go(binding.value, inner)
                fresh = f"v{next(counter)}_{rng.randint(0, 9)}"
                bindings.append(LetBinding(binder=local(fresh), value=bound))  # type: ignore[arg-type]
                inner[binding.binder.name] = fresh
            return LetValue(
                bindings=tuple(bindings),
                body=go(item.body, inner),  # type: ignore[arg-type]
                result_type=REAL,
            )
        if isinstance(item, Return):
            return Return(value=go(item.value, env))  # type: ignore[arg-type]
        if isinstance(item, Bind):
            fresh = f"w{next(counter)}_{rng.randint(0, 9)}"
            return Bind(
                binder=local(fresh),
                first=go(item.first, env),  # type: ignore[arg-type]
                then=go(item.then, {**env, item.binder.name: fresh}),  # type: ignore[arg-type]
            )
        raise TypeError(type(item))

    return go(term, {})  # type: ignore[return-value]


def test_alpha_hash_agrees_with_de_bruijn_on_random_terms() -> None:
    rng = random.Random(20261201)
    terms = [computation(rng, [], 4) for _ in range(TERMS)]
    hashes = [alpha_hash(term) for term in terms]
    forms = [reference(term) for term in terms]
    equal_pairs = 0
    for i in range(TERMS):
        for j in range(i + 1, TERMS):
            same_form = forms[i] == forms[j]
            equal_pairs += same_form
            assert (hashes[i] == hashes[j]) == same_form, (terms[i], terms[j])
    assert equal_pairs > 0


def test_capture_avoiding_renaming_preserves_the_alpha_hash() -> None:
    rng = random.Random(7)
    for _ in range(TERMS):
        term = computation(rng, [], 4)
        other = renamed(term, rng)
        assert reference(other) == reference(term)
        assert alpha_hash(other) == alpha_hash(term)


def test_free_locals_are_compared_by_name() -> None:
    assert alpha_hash(Return(value=Var(local=local("a")))) != alpha_hash(
        Return(value=Var(local=local("b")))
    )


def test_binding_structure_is_distinguished() -> None:
    inner = Bind(
        binder=local("a"),
        first=Return(value=LiteralValue(value=1.0, type=REAL)),
        then=Bind(
            binder=local("b"),
            first=Return(value=LiteralValue(value=2.0, type=REAL)),
            then=Return(value=Var(local=local("a"))),
        ),
    )
    outer = Bind(
        binder=local("a"),
        first=Return(value=LiteralValue(value=1.0, type=REAL)),
        then=Bind(
            binder=local("b"),
            first=Return(value=LiteralValue(value=2.0, type=REAL)),
            then=Return(value=Var(local=local("b"))),
        ),
    )
    assert alpha_hash(inner) != alpha_hash(outer)


def test_a_binder_type_is_content() -> None:
    real = Bind(
        binder=Local(name="a", type=REAL),
        first=Return(value=LiteralValue(value=1.0, type=REAL)),
        then=Return(value=LiteralValue(value=1.0, type=REAL)),
    )
    integer = real.with_(binder=Local(name="a", type=INT))
    assert alpha_hash(real) != alpha_hash(integer)


def test_alpha_equivalent_subterms_share_hashes_in_different_contexts() -> None:
    def shared(name: str) -> LetValue:
        return LetValue(
            bindings=(
                LetBinding(
                    binder=local(name), value=LiteralValue(value=1.0, type=REAL)
                ),
            ),
            body=Var(local=local(name)),
            result_type=REAL,
        )

    term = Bind(
        binder=local("outer"),
        first=Return(value=shared("p")),
        then=Return(
            value=TupleValue(
                items=(shared("q"), Var(local=local("outer"))), result_type=REAL
            )
        ),
    )
    found = {item.path: item.hash for item in alpha_hashes(term)}
    assert found[("first", "value")] == found[("then", "value", "items", 0)]
    assert found[()] == alpha_hash(term)


def test_hash_consing_returns_the_first_alpha_equivalent_term() -> None:
    table = HashConsTable()
    first = LetValue(
        bindings=(
            LetBinding(binder=local("x"), value=LiteralValue(value=3.0, type=REAL)),
        ),
        body=Var(local=local("x")),
        result_type=REAL,
    )
    second = renamed(first, random.Random(1))
    assert table.intern(first) is first
    assert table.intern(second) is first
    assert len(table) == 1
    assert table.intern(Return(value=first)) is not first
    assert len(table) == 2


def test_a_non_finite_literal_has_no_alpha_hash() -> None:
    with pytest.raises(ContentHashError):
        alpha_hash(LiteralValue(value=float("nan"), type=REAL))


def test_a_record_outside_the_wire_language_has_no_alpha_hash() -> None:
    with pytest.raises(ContentHashError, match="not a stable QIEC record"):
        alpha_hash(EntryParameter(name="x", type="Real", role="data"))
